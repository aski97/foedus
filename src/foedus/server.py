import logging
import os
import sys
import time
from collections.abc import Callable

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
from tensorflow import keras

from .aggregation import AggregationAlgorithm, FedAvg
from .compatibility import describe_model, different_settings
from .messages import ClientReport, ClientUpdate, FinalModel, GlobalModel, client_sort_key
from .transport.base import ServerTransport
from .results.metrics import MetricsCalculator
from .results.plots import PlotGenerator
from .results.summary import ResultsLogger
from .results.store import RunStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")


class FederatedServer:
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
        self._build_model = model
        self._class_names = class_names
        self.number_clients = number_clients
        self.number_rounds = number_rounds
        self._save_weights_path = save_weights_path
        self.aggregation_algorithm = FedAvg()
        self.weights = None
        self._seed = None
        self._clients_profiling_enabled = False
        self._evaluation_plots_enabled = True
        # results: <results_dir>/runs/<timestamp>_<configuration or algorithm>_<rounds>r_<clients>c[_tag]/
        self._results_dir = None  # default resolved lazily (see results_dir)
        self._run_tag = None
        self._run_metadata = {}
        self._run_config = None
        self.last_run_path = None
        self.logger = logging.getLogger(__name__)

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
            traffic = {report.client_id: {'bytes_sent': client.bytes_sent, 'bytes_received': client.bytes_received}
                       for client, report in zip(clients, reports)}
        finally:
            transport.close()

        now = time.time()
        ends = [t_connected] + round_ends
        timing = {'total_s': round(now - t_start, 2),
                  'wait_clients_s': round(t_connected - t_start, 2),
                  'federated_s': round(now - t_connected, 2),
                  'rounds_s': [round(b - a, 2) for a, b in zip(ends, ends[1:])]}
        self.last_run_path = self._save_results(reports, settings, traffic, timing, transport.name, architecture)
        return self.last_run_path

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
        differences = different_settings({client_id: client.get('training', {})
                                          for client_id, client in settings.items()},
                                         (self._run_config or {}).get('training'))
        if differences:
            self.logger.warning("The training settings are not the same:\n  %s", "\n  ".join(differences))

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
        by_client = {}
        for update in sorted(updates, key=lambda u: client_sort_key(u.client_id)):
            if update.client_id in by_client:
                raise ValueError(f"Two clients have the same id: {update.client_id}")
            by_client[update.client_id] = {'weights': update.weights, 'gradients': update.gradients,
                                            'n_training_samples': update.n_training_samples}
        self.weights = list(self.aggregation_algorithm.aggregate_weights(by_client, self.weights))

    def _save_results(self, reports: list[ClientReport], settings: dict, traffic: dict, timing: dict,
                      transport_name: str, architecture: dict) -> str:
        """Metrics, run folder (config.json, arrays), log summary and plots."""
        evaluations = {report.client_id: report for report in reports}
        algorithm_name = type(self.aggregation_algorithm).__name__
        class_names = self._class_names or [str(i) for i in range(reports[0].cm_federated.shape[-1])]
        processed = MetricsCalculator(algorithm_name, self.number_rounds, class_names).process(evaluations)
        store = RunStore(results_dir=self.results_dir, algorithm=self.aggregation_algorithm,
                         number_clients=self.number_clients, number_rounds=self.number_rounds,
                         tag=self._run_tag, metadata=self._run_metadata, run_config=self._run_config,
                         architecture=architecture)
        path = store.save(processed, evaluations, settings, timing=timing, transport=transport_name, traffic=traffic)

        reporter = ResultsLogger(logger=self.logger)
        reporter.log_summary(processed)
        reporter.log_client_profiling(evaluations, traffic, self._clients_profiling_enabled)
        if self._evaluation_plots_enabled:
            PlotGenerator(algorithm_name, class_names, self.number_rounds, output_dir=store.plots_dir).plot_all(
                processed, evaluations, self._clients_profiling_enabled)
        return path

    def enable_clients_profiling(self, value: bool) -> None:
        """
        It enables the profiling of the clients in order to receive KPIs from clients
        """
        self._clients_profiling_enabled = value

    def enable_evaluations_plots(self, value: bool) -> None:
        """
        If enabled it saves graphs of the evaluation data and KPI as PNG files in the plots folder of the run
        """
        self._evaluation_plots_enabled = value

    @property
    def results_dir(self) -> str:
        """
        Base folder for the results. Default: 'evaluations' next to the program that is running (e.g.
        experiments/emnist/results), or in the current folder in an interactive session.
        """
        if self._results_dir is None:
            program = getattr(sys.modules['__main__'], '__file__', None)
            base = os.path.dirname(os.path.abspath(program)) if program else os.getcwd()
            self._results_dir = os.path.join(base, "results")
        return self._results_dir

    def set_results_dir(self, path: str) -> None:
        """Set the base folder where runs are saved (a 'runs/' subfolder is created inside)."""
        self._results_dir = os.path.abspath(path)

    def set_run_tag(self, tag: str | None) -> None:
        """Optional suffix of the run folder name (e.g. 'lr0.01', 'smoke')."""
        self._run_tag = tag

    def set_run_metadata(self, **metadata) -> None:
        """Extra information stored in the run config.json (dataset, notes, seed, ...)."""
        self._run_metadata.update(metadata)

    def set_run_config(self, name: str, settings: dict) -> None:
        """
        Name and values of the configuration of this run, saved in config.json; the name is also the first part of the
        run folder. Called by RunConfig.create_server.
        """
        self._run_config = {'name': name, **settings}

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
