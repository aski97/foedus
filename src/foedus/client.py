import os
import logging
import zlib
from contextlib import contextmanager

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
from tensorflow import keras
from .compatibility import check_same_model, describe_model
from .messages import ClientReport, ClientUpdate, FinalModel, GlobalModel, LocalUpdate
from .training import ModelTrainer, TrainingConfig, check_dataset, shuffle_together
import time

# Configure module-level logging with a sensible default. The application can reconfigure if needed.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")


def client_seed(seed: int, client_id: int | str) -> int:
    """
    Seed of one client, derived from the seed of the run: with the same one for everybody, clients with the same
    number of samples would shuffle them in the same order.
    """
    return int(np.random.SeedSequence([seed, zlib.crc32(str(client_id).encode())]).generate_state(1)[0])


class FederatedClient:
    """
    Client of the federated learning: local data, model and training. It does not communicate: a transport
    (foedus.transport) delivers the server's requests to fit() every round and to finish() at the end.
    """

    def __init__(self, config: TrainingConfig, client_id: int | str, data: tuple, local_epochs: int = 1,
                 info: dict | None = None):
        """
        :param config: model and training settings
        :param data: x_train, x_test, y_train, y_test, with one-hot encoded labels
        :param local_epochs: training epochs per round
        :param info: extra information about this client saved with the results (e.g. data source, preprocessing)
        """
        self.id = client_id
        self._config = config
        self._local_epochs = local_epochs
        self._info = dict(info or {})
        self.x_train, self.x_test, self.y_train, self.y_test = check_dataset(data)
        self._n_classes = self.y_train.shape[1]
        # per-client logger
        self.logger = logging.getLogger(f"{__name__}.client_{client_id}")

        # random seed of this client (set_seed): data shuffling and TF random state
        self._seed = None
        self._rng = None
        self._prepared = False

        self.weights = None
        self.gradients = None

        # (accuracy, loss, confusion matrix) of every model received and of every model trained here
        self._global_evaluations = []
        self._local_evaluations = []

        self._model = None
        self._trainer = None
        self._initial_optimizer_state = []  # (variable, value) of every optimizer variable right after build

        # local update requested by the server's aggregation algorithm (sent with the first global model)
        self._local_update = LocalUpdate.TRAIN
        self._head_arrays = 0       # FedRep: weight arrays of the personal head (from the end of get_weights())
        self._head_epochs = 0
        self._base_epochs = 0
        self._personal_head = None  # FedRep: this client's head, kept across rounds

        self._shuffle_dataset_each_epoch = True

    # METHODS

    def _load_compiled_model(self) -> keras.Model:
        """ It loads the local model to be trained"""
        model = self._config.create_compiled_model()
        # create the optimizer state for every trainable variable, so that subsets of variables can be trained
        model.optimizer.build(model.trainable_variables)
        # initial values to restore before every local training (not all start at zero, e.g. Adagrad
        # accumulators or the loss scale of a LossScaleOptimizer)
        self._initial_optimizer_state = [(v, v.numpy()) for v in model.optimizer.variables]

        self.logger.info("Local model compiled with optimizer=%s loss=%s metric=%s", *(
            type(used).__name__ for used in (self._config.optimizer, self._config.loss, self._config.metric)))

        return model

    def _set_local_update(self, instructions: dict) -> None:
        """Local update requested by the server's aggregation algorithm (AggregationAlgorithm.client_instructions)."""
        self._local_update = LocalUpdate(instructions.get('local_update', LocalUpdate.TRAIN))
        details = ""
        if self._local_update == LocalUpdate.FEDREP:
            self._head_arrays = int(instructions['head_arrays'])
            self._head_epochs = int(instructions['head_epochs'])
            self._base_epochs = int(instructions['base_epochs'])
            if not 0 < self._head_arrays < len(self._model.weights):
                raise ValueError(f"head_arrays={self._head_arrays} is not valid for a model with "
                                 f"{len(self._model.weights)} weight arrays")
            details = (f" (head arrays={self._head_arrays}, head epochs={self._head_epochs}, "
                       f"base epochs={self._base_epochs})")
        self.logger.info("Local update: %s%s", self._local_update, details)

    def _update_weights(self, weights) -> None:
        """
        It loads the weights received from the server into the local model.
        With a personal head (FedRep), after the first round only the shared base is loaded.
        """
        weights = list(weights)
        if self._personal_head is not None:
            weights = weights[:len(weights) - self._head_arrays] + list(self._personal_head)
        self.weights = weights
        self._model.set_weights(weights)
        self.logger.debug("Local model weights updated (n_weights=%d)", len(weights))

    def _reset_optimizer_state(self) -> None:
        """
        Start a local training from a fresh optimizer, as assumed by FedAvg/FedOpt (TFF re-creates the client
        optimizer each round): every optimizer variable (moments, accumulators, step counter, learning rate, loss
        scale, ...) gets back the value it had right after build. With a learning-rate schedule the schedule
        restarts.
        """
        for variable, value in self._initial_optimizer_state:
            variable.assign(value)

    @staticmethod
    @contextmanager
    def _preserve_values(variables: list):
        """Restore the values of `variables` on exit (e.g. statistics that a training pass would update)."""
        saved = [v.numpy() for v in variables]
        try:
            yield
        finally:
            for v, value in zip(variables, saved):
                v.assign(value)

    def _train_part(self, trained: list, frozen: list, epochs: int, phase: str) -> None:
        """
        Train the weights in `trained` while those in `frozen` stay exactly unchanged: frozen trainable variables
        get no gradient step, frozen non-trainable ones (e.g. BatchNormalization moving statistics) are restored.
        Every phase starts from a fresh optimizer (FedRep, Algorithm 1): the step counter, and with it Adam's bias
        correction and a learning-rate schedule, does not carry over from the previous phase.
        """
        self._reset_optimizer_state()
        with self._preserve_values([v for v in frozen if not v.trainable]):
            self._run_epochs([v for v in trained if v.trainable], epochs, phase)

    def _fedrep_update(self) -> None:
        """FedRep local update: head with the base fixed, then base with the head fixed; only the base is sent."""
        split = len(self._model.weights) - self._head_arrays
        base, head = self._model.weights[:split], self._model.weights[split:]
        self._train_part(head, base, self._head_epochs, 'head')
        self._train_part(base, head, self._base_epochs, 'base')
        all_weights = self._model.get_weights()
        self._personal_head = all_weights[split:]
        self.weights = all_weights[:split]

    def _train_model(self) -> None:
        """Local update of one round, as requested by the server's aggregation algorithm (LocalUpdate)."""
        self._reset_optimizer_state()
        self.gradients = None
        if self._local_update == LocalUpdate.GRADIENT:
            self.logger.info("Computing the gradient on all %d local samples (no local training)", len(self.x_train))
            self.gradients = self._trainer.full_gradient(self.x_train, self.y_train)
            self.weights = self._model.get_weights()
        elif self._local_update == LocalUpdate.FEDREP:
            self._fedrep_update()
        else:
            self._run_epochs(self._model.trainable_variables, self._local_epochs, 'model')
            self.weights = self._model.get_weights()

    def _run_epochs(self, variables: list, epochs: int, phase: str) -> None:
        """Train `variables` for `epochs` epochs (the other variables are not updated by the optimizer)."""
        if epochs <= 0 or not variables:
            return
        self.logger.info("Starting training [%s]: epochs=%d batch_size=%d", phase, epochs, self._config.batch_size)

        for epoch in range(epochs):
            if self._shuffle_dataset_each_epoch:
                self.x_train, self.y_train = shuffle_together(self._rng, self.x_train, self.y_train)
                self.logger.debug("Shuffled training dataset for epoch %d", epoch + 1)

            accuracy, loss = self._trainer.train_epoch(self.x_train, self.y_train, variables)
            self.logger.info("[%s] Epoch %d result: Loss=%.6f Accuracy=%.6f", phase, epoch + 1, loss, accuracy)

    def _evaluate(self) -> tuple[float, float, np.ndarray]:
        """
        Evaluate the current weights on the test data, or on the validation data if the run has a validation fold.
        :return: accuracy, loss and confusion matrix
        """
        accuracy, loss, matrix = self._trainer.evaluate(self.x_test, self.y_test)
        self.logger.info("Evaluation: Loss=%.6f Accuracy=%.6f", loss, accuracy)
        self.logger.info("Confusion Matrix (Percentage):\n%s", matrix)
        return accuracy, loss, matrix

    def _evaluate_global_model(self) -> tuple[float, float]:
        """
        Evaluate the model received from the server, before the local update changes it.
        :return: accuracy and loss
        """
        self._global_evaluations.append(self._evaluate())
        return self._global_evaluations[-1][:2]

    def _evaluate_local_model(self) -> None:
        """Evaluate the model after the local update."""
        self._local_evaluations.append(self._evaluate())

    def _stack_evaluations(self, evaluations: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
        """
        Arrays for the report.
        :return: [accuracy, loss], shape (models, 2), and confusion matrices, shape (models, classes, classes)
        """
        metrics = np.array([evaluation[:2] for evaluation in evaluations], dtype=float)
        matrices = np.array([evaluation[2] for evaluation in evaluations], dtype=float)
        return metrics.reshape(-1, 2), matrices.reshape(-1, self._n_classes, self._n_classes)

    def prepare(self) -> None:
        """
        Build the compiled local model. Called once by the transports before the first request (later calls do
        nothing). With a seed, the random state is set here, so the client's randomness does not depend on what ran
        before it in the same process. Setting the seed affects the whole process: clients (and a server) sharing a
        process must be prepared one at a time, not from concurrent threads.
        """
        if self._prepared:
            return
        if self._seed is not None:
            keras.utils.set_random_seed(self._seed)
        # own generator for data shuffling: clients sharing a process do not draw from the same sequence
        self._rng = np.random.RandomState(self._seed)
        self._model = self._load_compiled_model()
        self._trainer = ModelTrainer(self._model, self._config)
        self._prepared = True

    def fit(self, request: GlobalModel) -> ClientUpdate:
        """
        One round: evaluate the received global model, run the local update starting from it and evaluate the result.
        """
        self.prepare()
        first_round = request.instructions is not None
        if first_round:
            if request.architecture is not None:
                check_same_model(describe_model(self._model), request.architecture, self.id)
            self._set_local_update(request.instructions)
        self._update_weights(request.weights)
        # perf_counter: unlike time(), it does not jump when the device synchronizes its clock
        start = time.perf_counter()
        accuracy, loss = self._evaluate_global_model()
        training_start = time.perf_counter()
        self._train_model()
        training_end = time.perf_counter()
        self._evaluate_local_model()
        training_time = training_end - training_start
        evaluation_time = time.perf_counter() - start - training_time
        self.logger.info("Round completed (training %.3fs, evaluation %.3fs)", training_time, evaluation_time)
        return ClientUpdate(client_id=self.id, weights=self.weights, gradients=self.gradients,
                            n_training_samples=len(self.y_train),
                            evaluation=(accuracy, loss),
                            settings=self._settings() if first_round else None,
                            training_time_s=training_time, evaluation_time_s=evaluation_time)

    def finish(self, request: FinalModel) -> ClientReport:
        """End of the federated learning: evaluate the final model and report every evaluation."""
        self.prepare()
        self._update_weights(request.weights)
        self._evaluate_global_model()
        global_evaluations, global_matrices = self._stack_evaluations(self._global_evaluations)
        local_evaluations, local_matrices = self._stack_evaluations(self._local_evaluations)
        return ClientReport(client_id=self.id, global_evaluations=global_evaluations,
                            local_evaluations=local_evaluations, global_confusion_matrices=global_matrices,
                            local_confusion_matrices=local_matrices)

    def _settings(self) -> dict:
        """How this client trains, stored by the server in the run config.json."""
        # epochs actually run per round
        local_epochs = {LocalUpdate.TRAIN: self._local_epochs, LocalUpdate.GRADIENT: 0,
                        LocalUpdate.FEDREP: self._head_epochs + self._base_epochs}[self._local_update]
        settings = {'local_update': str(self._local_update), 'local_epochs': local_epochs,
                    # n_test_samples: the ones used for the evaluation, so validation data if there is a fold
                    'n_train_samples': len(self.y_train), 'n_test_samples': len(self.y_test),
                    'training': self._config.settings()}
        if self._local_update == LocalUpdate.FEDREP:
            settings.update(head_epochs=self._head_epochs, base_epochs=self._base_epochs,
                            head_arrays=self._head_arrays)
        return {**settings, **self._info}

    def set_seed(self, seed: int = 1) -> None:
        """
        Reproducible training: deterministic TF operations and a fixed random seed for this client (data shuffling,
        dropout, ...). Results then depend neither on the transport nor on the other clients in the same process.
        :param seed: the same for all the clients of a run: each one derives its own from it and from its id
        """
        self._seed = client_seed(seed, self.id)
        tf.config.experimental.enable_op_determinism()

    def shuffle_dataset_each_epoch(self, value: bool) -> None:
        """If True it shuffles the training dataset randomly before each epoch. Enabled by default."""
        self._shuffle_dataset_each_epoch = value
