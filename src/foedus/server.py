import logging
import os
import time
from collections.abc import Callable

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
from tensorflow import keras

from .aggregation import AggregationAlgorithm, FedAvg
from .compatibility import describe_model, different_settings
from .messages import ClientReport, ClientUpdate, FinalModel, GlobalModel, client_sort_key
from .transport.base import ClientProxy, ServerTransport
from .results.completed_run import ClientResult
from .results.recorded_run import RecordedRun
from .results.store import TEST_DATA, describe_algorithm
from .results.summary import ResultsLogger

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")


class FederatedServer(RecordedRun):
    """
    Server of the federated learning: global model, rounds, aggregation and results. It does not communicate:
    run() reaches the clients through a transport (foedus.transport), e.g. TCP or in the same process.
    """

    def __init__(self, model: Callable[[], keras.Model], number_clients: int, number_rounds: int,
                 class_names: list[str] | None = None, save_weights_path: str | None = None):
        """
        :param model: builds the model; its initial weights are the first global model
        :param class_names: names shown in the confusion matrix (default: the class numbers)
        :param save_weights_path: where to save the final global model
        """
        super().__init__(number_clients, number_rounds, class_names)
        self._build_model = model
        self._save_weights_path = save_weights_path
        self.aggregation_algorithm = FedAvg()
        self.weights = None
        self._seed = None
        self._clients_profiling_enabled = False

    def run(self, transport: ServerTransport) -> str:
        """
        Federated learning with the clients reached through `transport`: every round each client evaluates the
        global model and runs its local update, then the updates are aggregated; at the end every client evaluates
        the final model and the results are saved.
        :return: folder of the saved run
        """
        t_start = time.time()
        # built before the seeded initialization, so that it does not change the random state that follows it
        model = self._build_model()
        self._check_class_names(model)
        self.aggregation_algorithm.trainable_arrays = [bool(variable.trainable) for variable in model.weights]
        architecture = describe_model(model)
        if self.weights is None:
            self.weights = self._initialize_federated_model()
        try:
            clients = transport.connect(self.number_clients)
            t_connected = time.time()
            round_ends = []
            settings = {}
            instructions = {'profiling': self._clients_profiling_enabled,
                            **self.aggregation_algorithm.client_instructions()}
            for round_index in range(self.number_rounds):
                first_round = round_index == 0
                request = GlobalModel(self.weights, instructions, architecture) if first_round else \
                    GlobalModel(self.weights)
                updates = transport.call_all(clients, lambda client: client.fit(request))
                self._aggregate(updates)
                if first_round:
                    settings = {update.client_id: update.settings or {} for update in updates}
                    self._warn_about_different_settings(settings)
                round_ends.append(time.time())
                self._log_round(round_index, updates)
            if self._save_weights_path is not None:
                self.save_global_weights(self._save_weights_path)
            final_model = FinalModel(self.weights)
            reports = transport.call_all(clients, lambda client: client.finish(final_model))
            results = {report.client_id: self._client_result(report, client, settings.get(report.client_id, {}))
                       for client, report in zip(clients, reports)}
        finally:
            transport.close()

        now = time.time()
        ends = [t_connected] + round_ends
        timing = {'total_s': round(now - t_start, 2),
                  'wait_clients_s': round(t_connected - t_start, 2),
                  'federated_s': round(now - t_connected, 2),
                  'rounds_s': [round(b - a, 2) for a, b in zip(ends, ends[1:])]}
        run = self._record(results, describe_algorithm(self.aggregation_algorithm), timing, architecture,
                           transport=transport.name)
        ResultsLogger(self.logger).log_client_profiling(run)
        return self.last_run_path

    @staticmethod
    def _client_result(report: ClientReport, client: ClientProxy, settings: dict) -> ClientResult:
        return ClientResult(accuracy=report.evaluation_federated[:, 0], loss=report.evaluation_federated[:, 1],
                            confusion_matrix=report.cm_federated[-1], settings=settings,
                            training_time_s=report.training_execution_time, bytes_sent=client.bytes_sent,
                            bytes_received=client.bytes_received, profiling=report.info_profiling)

    def _initialize_federated_model(self) -> list:
        """
        Initial weights of the global model, set by the "kernel_initializer" of the layers (reproducible with set_seed).
        """
        if self._seed is not None:
            keras.utils.set_random_seed(self._seed)
        weights = self._build_model().get_weights()
        self.logger.info("Initialized federated model with %d weight tensors", len(weights))
        return weights

    def _warn_about_different_settings(self, settings: dict) -> None:
        """
        Clients may train with settings different from each other, or from the server's RunConfig, on purpose but also
        by mistake: make it visible.
        """
        def compared(source: dict) -> dict:
            return {**source.get('training', {}), 'evaluated_on': source.get('evaluated_on', TEST_DATA)}

        run_config = self._run_config or {}
        differences = different_settings({client_id: compared(client) for client_id, client in settings.items()},
                                         compared(run_config) if 'training' in run_config else None)
        if differences:
            self.logger.warning("The settings are not the same:\n  %s", "\n  ".join(differences))

    def _log_round(self, round_index: int, updates: list[ClientUpdate]) -> None:
        """
        Progress of the run. The clients evaluate the model they receive, so the accuracy known at the end of a round
        is the one of the model it started from (mean over the clients, as in the results).
        """
        accuracy, loss = np.mean([update.evaluation for update in updates], axis=0)
        evaluated = f"model of round {round_index}" if round_index > 0 else "initial model"
        self.logger.info("Round %d/%d completed (%s: accuracy %.4f, loss %.4f)", round_index + 1, self.number_rounds,
                         evaluated, accuracy, loss)

    def _aggregate(self, updates: list[ClientUpdate]) -> None:
        """New global model from the clients' updates (always in client id order: the result is reproducible)."""
        updates = sorted(updates, key=lambda update: client_sort_key(update.client_id))
        client_ids = set()
        for update in updates:
            if update.client_id in client_ids:
                raise ValueError(f"Two clients have the same id: {update.client_id}")
            client_ids.add(update.client_id)
        self.weights = list(self.aggregation_algorithm.aggregate_weights(updates, self.weights))

    def enable_clients_profiling(self, value: bool) -> None:
        """
        It enables the profiling of the clients in order to receive KPIs from clients
        """
        self._clients_profiling_enabled = value

    def set_aggregation_algorithm(self, aggregation_algorithm: AggregationAlgorithm) -> None:
        """
        It sets the aggregation algorithm to use in the federated learning process.
        """
        self.aggregation_algorithm = aggregation_algorithm

    def save_global_weights(self, file_path) -> None:
        """
        It saves the federated weights at the specified path.
        :param file_path: path where to save the weights
        """
        directory = os.path.dirname(file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        # save as object-array (allow_pickle=True) to preserve a list of arrays
        np.save(file_path, np.array(self.weights, dtype=object), allow_pickle=True)
        self.logger.info("Saved federated weights to %s", file_path)

    def load_initial_weights(self, file_path) -> None:
        """
        It initializes the federated model with the loaded weights at the specified path.
        :param file_path: path of the weights.
        """
        self.weights = list(np.load(file_path, allow_pickle=True))

    def set_seed(self, seed: int = 1) -> None:
        """Reproducible runs: deterministic TF operations and the same initial global model (random seed)."""
        self._seed = seed
        tf.config.experimental.enable_op_determinism()
