import os
import logging
from contextlib import contextmanager

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix
from .compatibility import check_same_model, describe_model
from .messages import ClientReport, ClientUpdate, FinalModel, GlobalModel, LocalUpdate
from .training import TrainingConfig, check_dataset, regularization_loss
import time

# Configure module-level logging with a sensible default. The application can reconfigure if needed.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")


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

        # Profiling configuration (modes: 'none', 'light', 'tracemalloc', 'trace')
        self._profiling_mode = 'none'
        # If True and profiling is enabled, collect per-epoch timings/memory
        self._profiling_sample_per_epoch = False
        # Flag that indicates whether profiling is enabled (set by the instructions of the first global model)
        self._is_profiling = False
        # Aggregated profiling info
        self._training_execution_time = 0
        self._epoch_times = []           # list of per-epoch elapsed times (if sampling enabled)
        self._epoch_mem_peak = []        # list of per-epoch mem peaks (if sampling enabled)
        self._info_profiling = {
            'train_samples': 0,
            'test_samples': 0,
            'training_n_instructions': 0,
            'max_ram_used': 0,
            'profiling_mode': self._profiling_mode,
            'epoch_times': self._epoch_times,
            'epoch_mem_peak': self._epoch_mem_peak}
        self.weights = None
        self.gradients = None

        self.evaluation_data_federated_model = np.empty((0, 2), dtype=float)
        self.evaluation_data_training_model = np.empty((0, 2), dtype=float)
        self.confusion_matrix_federated_model = np.empty((0, self._n_classes, self._n_classes), dtype=float)
        self.confusion_matrix_training_model = np.empty((0, self._n_classes, self._n_classes), dtype=float)

        self._model = None
        self._train_steps = {}  # compiled train step per set of trained variables
        self._gradient_step = None
        self._initial_optimizer_state = []  # (variable, value) of every optimizer variable right after build
        # compiled per instance (a tf.function on the method would be shared and retraced by every client object)
        self._test_step = tf.function(self._inference, reduce_retracing=True)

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

    def _get_train_step(self, variables: list):
        """
        Compiled optimization step that updates only `variables` and returns the predictions, so the caller
        never runs the model again in eager mode. reduce_retracing: the last, smaller batch does not trigger a new
        trace. One step is compiled and cached per set of variables.
        """
        key = tuple(id(v) for v in variables)
        if key not in self._train_steps:
            model, loss_fn = self._model, self._config.loss

            @tf.function(reduce_retracing=True)
            def train_step(x, y):
                with tf.GradientTape() as tape:
                    predictions = model(x, training=True)
                    objective = loss_fn(y, predictions) + regularization_loss(model)
                gradients = tape.gradient(objective, variables)
                model.optimizer.apply_gradients(zip(gradients, variables))
                return predictions

            self._train_steps[key] = train_step
        return self._train_steps[key]

    def _reset_optimizer_state(self) -> None:
        """
        Start a local training from a fresh optimizer, as assumed by FedAvg/FedOpt (TFF re-creates the client
        optimizer each round): every optimizer variable (moments, accumulators, step counter, learning rate, loss
        scale, ...) gets back the value it had right after build. With a learning-rate schedule the schedule
        restarts.
        """
        for variable, value in self._initial_optimizer_state:
            variable.assign(value)

    def _inference(self, x):
        """Forward pass in inference mode: loss, metric and confusion matrix are computed from its output."""
        return self._model(x, training=False)

    def _full_gradient(self) -> list:
        """
        Average gradient of the loss over ALL local training data at the current model, without updating it.
        Returns one entry per array of model.get_weights(): the gradient, or None for non-trainable arrays.
        Per-batch mean gradients are weighted by the batch size, so the result is the mean over all samples
        (identical to the full-batch gradient, except for layers that depend on the batch, such as
        BatchNormalization, whose statistics are computed per mini-batch: batches keep memory bounded).
        """
        variables = self._model.trainable_variables
        if self._gradient_step is None:
            model, loss_fn = self._model, self._config.loss

            @tf.function(reduce_retracing=True)
            def gradient_step(x, y):
                with tf.GradientTape() as tape:
                    loss_value = loss_fn(y, model(x, training=True)) + regularization_loss(model)
                gradients = tape.gradient(loss_value, variables)
                # dense gradients: IndexedSlices (e.g. Embedding) become tensors, None (variable unused by the
                # loss) becomes zeros
                return [tf.zeros_like(v) if g is None else tf.convert_to_tensor(g)
                        for g, v in zip(gradients, variables)]

            self._gradient_step = gradient_step

        n_samples = len(self.x_train)
        total = [np.zeros(v.shape, dtype=np.float64) for v in variables]
        for step in range(0, n_samples, self._config.batch_size):
            x_batch = self.x_train[step:step + self._config.batch_size]
            y_batch = self.y_train[step:step + self._config.batch_size]
            for acc, grad in zip(total, self._gradient_step(x_batch, y_batch)):
                acc += grad.numpy() * len(x_batch)
        by_variable = {id(v): (acc / n_samples).astype(np.float32) for v, acc in zip(variables, total)}
        return [by_variable.get(id(v)) for v in self._model.weights]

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
        # reset per-run epoch info if sampling
        if self._profiling_sample_per_epoch:
            self._epoch_times.clear()
            self._epoch_mem_peak.clear()

        self.gradients = None
        if self._local_update == LocalUpdate.GRADIENT:
            self.logger.info("Computing the gradient on all %d local samples (no local training)", len(self.x_train))
            self.gradients = self._full_gradient()
            self.weights = self._model.get_weights()
        elif self._local_update == LocalUpdate.FEDREP:
            self._fedrep_update()
        else:
            self._run_epochs(self._model.trainable_variables, self._local_epochs, 'model')
            self.weights = self._model.get_weights()

        # evaluate the locally trained model
        self._evaluate_model(self._model)

        # attach epoch-level data to info_profiling
        if self._profiling_sample_per_epoch:
            self._info_profiling['epoch_times'] = list(self._epoch_times)
            self._info_profiling['epoch_mem_peak'] = list(self._epoch_mem_peak)

    def _run_epochs(self, variables: list, epochs: int, phase: str) -> None:
        """Train `variables` for `epochs` epochs (the other variables are not updated by the optimizer)."""
        if epochs <= 0 or not variables:
            return
        self.logger.info("Starting training [%s]: epochs=%d batch_size=%d", phase, epochs, self._config.batch_size)
        train_step = self._get_train_step(variables)

        for epoch in range(epochs):
            epoch_start = time.time() if self._profiling_sample_per_epoch else None
            if self._shuffle_dataset_each_epoch:
                indices = np.arange(self.x_train.shape[0])
                self._rng.shuffle(indices)
                self.x_train = self.x_train[indices]
                self.y_train = self.y_train[indices]
                self.logger.debug("Shuffled training dataset for epoch %d", epoch + 1)

            batch_predictions = []

            # Iterate over the batches of the dataset.
            for step in range(0, len(self.x_train), self._config.batch_size):
                x_batch = self.x_train[step:step + self._config.batch_size]
                y_batch = self.y_train[step:step + self._config.batch_size]

                batch_predictions.append(train_step(x_batch, y_batch))

            # Epoch metrics from the predictions of the training steps (mean over samples, not over batches)
            epoch_predictions = tf.concat(batch_predictions, axis=0)
            epoch_loss = float(self._config.loss(self.y_train, epoch_predictions))
            epoch_accuracy = self._config.create_metric()
            epoch_accuracy.update_state(self.y_train, epoch_predictions)

            self.logger.info("[%s] Epoch %d result: Loss=%.6f Accuracy=%.6f", phase, epoch + 1, epoch_loss, float(epoch_accuracy.result()))

            # per-epoch profiling sample
            if self._profiling_sample_per_epoch:
                epoch_time = time.time() - epoch_start if epoch_start is not None else 0.0
                self._epoch_times.append(epoch_time)
                try:
                    import tracemalloc
                    if tracemalloc.is_tracing():
                        _, peak = tracemalloc.get_traced_memory()
                        self._epoch_mem_peak.append(peak)
                    else:
                        import resource
                        used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        self._epoch_mem_peak.append(used)
                except Exception:
                    self._epoch_mem_peak.append(0)
                self.logger.debug("Epoch %d profiling: time=%.3fs mem_peak=%d", epoch + 1, epoch_time, self._epoch_mem_peak[-1])

    def _evaluate_model(self, model=None) -> np.ndarray:
        """
        It evaluates the model with test dataset.
        :param model: model to evaluate, otherwise it loads it.
        :return: numpy array of (accuracy, loss)
        """
        is_evaluating_fm = False

        if model is None:
            model = self._model
            is_evaluating_fm = True

        # model is always self._model (the federated or the locally trained weights are loaded in it)
        batch_predictions = []
        for step in range(0, len(self.x_test), self._config.batch_size):
            batch_predictions.append(self._test_step(self.x_test[step:step + self._config.batch_size]))

        y_pred = tf.concat(batch_predictions, axis=0).numpy()
        test_loss = float(self._config.loss(self.y_test, y_pred))  # mean over samples
        test_accuracy = self._config.create_metric()
        test_accuracy.update_state(self.y_test, y_pred)
        test_accuracy = float(test_accuracy.result())

        self.logger.info("Test Loss: %.6f, Test Accuracy: %.6f", test_loss, test_accuracy)

        # Confusion Matrix (from the same predictions)
        cm = confusion_matrix(np.argmax(self.y_test, axis=1), np.argmax(y_pred, axis=1), normalize="true",
                              labels=list(range(self._n_classes)))

        cm_percentage = np.round(cm, 2)

        self.logger.info("Confusion Matrix (Percentage):\n%s", cm_percentage)

        evaluation_data = np.array([[test_accuracy, test_loss]])

        if is_evaluating_fm is True:
            # It's using federated weights
            self.evaluation_data_federated_model = np.append(self.evaluation_data_federated_model, evaluation_data,
                                                             axis=0)
            self.confusion_matrix_federated_model = np.append(self.confusion_matrix_federated_model, [cm_percentage],
                                                              axis=0)

        else:
            # It's using training weights
            self.evaluation_data_training_model = np.append(self.evaluation_data_training_model, evaluation_data,
                                                            axis=0)
            self.confusion_matrix_training_model = np.append(self.confusion_matrix_training_model, [cm_percentage],
                                                             axis=0)

        return evaluation_data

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
        self._prepared = True

    def fit(self, request: GlobalModel) -> ClientUpdate:
        """One round: evaluate the received global model, then run the local update starting from it."""
        self.prepare()
        first_round = request.instructions is not None
        if first_round:
            if request.architecture is not None:
                check_same_model(describe_model(self._model), request.architecture, self.id)
            self._follow(request.instructions)
        self._update_weights(request.weights)
        accuracy, loss = self._evaluate_model()[0]
        self._train_round()
        return ClientUpdate(client_id=self.id, weights=self.weights, gradients=self.gradients,
                            n_training_samples=len(self.y_train),
                            evaluation=(float(accuracy), float(loss)),
                            settings=self._settings() if first_round else None)

    def finish(self, request: FinalModel) -> ClientReport:
        """End of the federated learning: evaluate the final model and report every evaluation."""
        self.prepare()
        self._update_weights(request.weights)
        self._evaluate_model()
        info_profiling = None
        if self._is_profiling:
            info_profiling = {**self._info_profiling, 'train_samples': len(self.y_train),
                              'test_samples': len(self.y_test)}
        return ClientReport(client_id=self.id,
                            evaluation_federated=self.evaluation_data_federated_model,
                            evaluation_training=self.evaluation_data_training_model,
                            cm_federated=self.confusion_matrix_federated_model,
                            cm_training=self.confusion_matrix_training_model,
                            training_execution_time=self._training_execution_time,
                            info_profiling=info_profiling)

    def _follow(self, instructions: dict) -> None:
        """Instructions sent by the server with the first global model: profiling and the algorithm's local update."""
        self._is_profiling = instructions.get('profiling', False)
        # accept explicit profiling mode: 'none'|'light'|'tracemalloc'|'trace'
        self._profiling_mode = instructions.get('profiling_mode', 'trace' if self._is_profiling else 'none')
        # per-epoch sampling
        self._profiling_sample_per_epoch = instructions.get('profiling_sample_per_epoch', False)
        self._info_profiling['profiling_mode'] = self._profiling_mode
        self.logger.info("Profiling enabled: %s mode=%s sample_per_epoch=%s", self._is_profiling,
                         self._profiling_mode, self._profiling_sample_per_epoch)
        self._set_local_update(instructions)

    def _train_round(self) -> None:
        """Local update of one round (with the configured profiling), timed in training_execution_time."""
        start_time = time.time()

        # train model with new weights — choose profiling strategy
        if self._is_profiling and self._profiling_mode == 'trace':
            import trace
            self.logger.info("Running detailed instruction trace for profiling (trace.Trace)")
            tracer = trace.Trace(count=True, trace=False, timing=True)
            tracer.runfunc(self._train_model)
            stats = tracer.results()
            try:
                n_instructions = sum(stats.counts.values())
            except Exception:
                n_instructions = 0
            self._info_profiling['training_n_instructions'] += int(n_instructions)
            self.logger.info("Trace profiling: instructions=%d", n_instructions)

        elif self._is_profiling and self._profiling_mode == 'tracemalloc':
            import tracemalloc
            self.logger.info("Starting tracemalloc profiling")
            tracemalloc.start()
            self._train_model()
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self._info_profiling['max_ram_used'] = max(self._info_profiling.get('max_ram_used', 0), peak)
            self.logger.info("Tracemalloc peak memory: %d bytes", peak)

        else:
            # 'light' or 'none' fallback
            if self._is_profiling and self._profiling_mode == 'light':
                import resource
                self.logger.info("Running light profiling (time + resource usage)")
                # run training but _train_model collects epoch times if configured
                self._train_model()
                used_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                self._info_profiling['max_ram_used'] = max(self._info_profiling.get('max_ram_used', 0), used_memory)
                self.logger.info("Light profiling: max_ram=%d", used_memory)
            else:
                # no profiling
                self._train_model()

        execution_time = time.time() - start_time
        self._training_execution_time += execution_time
        self.logger.info("Training finished for this round (elapsed=%.3fs)", execution_time)

    def _settings(self) -> dict:
        """How this client trains, stored by the server in the run config.json."""
        # epochs actually run per round
        local_epochs = {LocalUpdate.TRAIN: self._local_epochs, LocalUpdate.GRADIENT: 0,
                        LocalUpdate.FEDREP: self._head_epochs + self._base_epochs}[self._local_update]
        settings = {'local_update': str(self._local_update), 'local_epochs': local_epochs,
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
        """
        self._seed = seed
        tf.config.experimental.enable_op_determinism()

    def shuffle_dataset_each_epoch(self, value: bool) -> None:
        """If True it shuffles the training dataset randomly before each epoch. Enabled by default."""
        self._shuffle_dataset_each_epoch = value
