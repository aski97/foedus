"""Centralized baseline: how well the model would learn if the data of the clients could be put together."""
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .compatibility import describe_model
from .costs import peak_memory_mb
from .messages import client_sort_key
from .results.completed_run import ClientResult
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
        start = time.perf_counter()
        if self._config.seed is not None:
            # same seed, same initial model as the federation
            keras.utils.set_random_seed(self._config.seed)
            tf.config.experimental.enable_op_determinism()
        rng = np.random.RandomState(self._config.seed)
        model = self._config.training.create_compiled_model()
        self._check_class_names(model)
        trainer = ModelTrainer(model, self._config.training)
        x_train, y_train = (np.concatenate([data[i] for data in self._data.values()]) for i in (0, 2))

        evaluations = [self._evaluate(trainer)]
        training_times, evaluation_times = [], []
        for round_index in range(self.number_rounds):
            training_start = time.perf_counter()
            for _ in range(self._config.local_epochs):
                x_train, y_train = shuffle_together(rng, x_train, y_train)
                trainer.train_epoch(x_train, y_train)
            training_end = time.perf_counter()
            evaluations.append(self._evaluate(trainer))
            training_times.append(training_end - training_start)
            evaluation_times.append(time.perf_counter() - training_end)
            accuracy, loss = np.mean([evaluation[:2] for evaluation in evaluations[-1]], axis=0, dtype=float)
            self.logger.info("Round %d/%d completed (accuracy %.4f, loss %.4f)", round_index + 1, self.number_rounds,
                             accuracy, loss)

        costs = {'training_time_s': np.array(training_times), 'evaluation_time_s': np.array(evaluation_times)}
        timing = {'total_s': round(time.perf_counter() - start, 2),
                  'rounds_s': [round(seconds, 2) for seconds in sum(costs.values()).tolist()]}
        self._record(self._client_results(evaluations), {'name': CENTRALIZED, 'params': {}}, timing,
                     describe_model(model), costs=costs, peak_memory_mb=peak_memory_mb())
        return self.last_run_path

    def _evaluate(self, trainer: ModelTrainer) -> list[tuple]:
        """(accuracy, loss, confusion matrix) of the current model on the test or validation data of every client."""
        return [trainer.evaluate(x_test, y_test) for _, x_test, _, y_test in self._data.values()]

    def _client_results(self, evaluations: list) -> dict[int | str, ClientResult]:
        """
        Results of every client from the evaluations of the single model.
        :param evaluations: the result of _evaluate for every round, initial model included
        """
        results = {}
        for (client_id, data), client_evaluations in zip(self._data.items(), zip(*evaluations)):
            accuracy, loss, matrices = zip(*client_evaluations)
            results[client_id] = ClientResult(
                accuracy=np.array(accuracy), loss=np.array(loss), confusion_matrix=matrices[-1],
                settings={'n_train_samples': len(data[0]), 'n_test_samples': len(data[1])},
                training_data_bytes=data[0].nbytes + data[2].nbytes)
        return results
