"""Centralized baseline: how well the model would learn if the data of the clients could be put together."""
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .compatibility import describe_model
from .messages import ClientReport, client_sort_key
from .results.recorded_run import RecordedRun
from .results.store import CENTRALIZED
from .run_config import RunConfig
from .training import ModelTrainer, check_dataset, shuffle_together


class CentralizedLearning(RecordedRun):
    """
    Trains one model on the data of all the clients and evaluates it on each of them, as a federation does, so the
    results can be compared. A round is `local_epochs` epochs on all the data followed by an evaluation, without any
    aggregation: the optimizer keeps its state for the whole run and the algorithm of the configuration is ignored.
    """

    def __init__(self, config: RunConfig, data: dict, class_names: list[str] | None = None):
        """
        :param config: the configuration of the federation; with another number_rounds the baseline is shorter or longer
        :param data: {client_id: (x_train, x_test, y_train, y_test)}, the same data of the clients
        :param class_names: names shown in the confusion matrix (default: the class numbers)
        """
        super().__init__(config.number_clients, config.number_rounds, class_names)
        if len(data) != config.number_clients:
            raise ValueError(f"The configuration has {config.number_clients} clients, the data {len(data)}")
        self._config = config
        self._data = {client_id: config.split(client_id, check_dataset(data[client_id]))
                      for client_id in sorted(data, key=client_sort_key)}
        self.set_run_config(CENTRALIZED, {key: value for key, value in config.settings().items()
                                          if key not in ('algorithm', 'algorithm_params')})

    def run(self) -> str:
        """
        Train, evaluate and save the results.
        :return: folder of the saved run
        """
        start = time.time()
        if self._config.seed is not None:
            # same seed, same initial model as the federation
            keras.utils.set_random_seed(self._config.seed)
            tf.config.experimental.enable_op_determinism()
        rng = np.random.RandomState(self._config.seed)
        model = self._config.training.create_compiled_model()
        trainer = ModelTrainer(model, self._config.training)
        x_train, y_train = (np.concatenate([data[i] for data in self._data.values()]) for i in (0, 2))

        evaluations = [self._evaluate(trainer)]
        rounds_s = []
        for round_index in range(self.number_rounds):
            round_start = time.time()
            for _ in range(self._config.local_epochs):
                x_train, y_train = shuffle_together(rng, x_train, y_train)
                trainer.train_epoch(x_train, y_train)
            evaluations.append(self._evaluate(trainer))
            rounds_s.append(round(time.time() - round_start, 2))
            accuracy, loss = np.mean([evaluation[:2] for evaluation in evaluations[-1]], axis=0, dtype=float)
            self.logger.info("Round %d/%d completed (accuracy %.4f, loss %.4f)", round_index + 1, self.number_rounds,
                             accuracy, loss)

        settings = {client_id: {'n_train_samples': len(data[0]), 'n_test_samples': len(data[1])}
                    for client_id, data in self._data.items()}
        timing = {'total_s': round(time.time() - start, 2), 'rounds_s': rounds_s}
        return self._record(self._reports(evaluations), {'name': CENTRALIZED, 'params': {}}, settings, timing,
                            describe_model(model))

    def _evaluate(self, trainer: ModelTrainer) -> list[tuple]:
        """(accuracy, loss, confusion matrix) of the current model on the test or validation data of every client."""
        return [trainer.evaluate(x_test, y_test) for _, x_test, _, y_test in self._data.values()]

    def _reports(self, evaluations: list) -> list[ClientReport]:
        """The evaluations of every round in the form used by the clients of a federation, which here do not train."""
        reports = []
        for client_id, client_evaluations in zip(self._data, zip(*evaluations)):
            matrices = np.array([matrix for _, _, matrix in client_evaluations])
            reports.append(ClientReport(
                client_id=client_id,
                evaluation_federated=np.array([(accuracy, loss) for accuracy, loss, _ in client_evaluations]),
                evaluation_training=np.empty((0, 2)),
                cm_federated=matrices,
                cm_training=np.empty((0, *matrices.shape[1:])),
                training_execution_time=0.0))
        return reports
