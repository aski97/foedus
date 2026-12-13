"""What a federated and a centralized run have in common: how their results are named, saved and plotted."""
import logging
import os
import sys

from .metrics import MetricsCalculator
from .plots import PlotGenerator
from .store import RunStore
from .summary import ResultsLogger


class RecordedRun:
    """A training whose results are saved as a run: base of FederatedServer and CentralizedLearning."""

    def __init__(self, number_clients: int, number_rounds: int, class_names: list[str] | None = None):
        self.number_clients = number_clients
        self.number_rounds = number_rounds
        self._class_names = class_names
        self._evaluation_plots_enabled = True
        # results: <results_dir>/runs/<timestamp>_<configuration or algorithm>_<rounds>r_<clients>c[_tag]/
        self._results_dir = None  # default resolved lazily (see results_dir)
        self._run_tag = None
        self._run_metadata = {}
        self._run_config = None
        self.last_run_path = None
        self.logger = logging.getLogger(type(self).__module__)

    def enable_evaluations_plots(self, value: bool) -> None:
        """
        If enabled it saves graphs of the evaluation data and KPI as PNG files in the plots folder of the run
        """
        self._evaluation_plots_enabled = value

    @property
    def results_dir(self) -> str:
        """
        Base folder for the results. Default: 'results' next to the program that is running (e.g.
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
        run folder. Set by RunConfig.create_server and by CentralizedLearning.
        """
        self._run_config = {'name': name, **settings}

    def _record(self, reports: list, algorithm: dict, settings: dict, timing: dict, architecture: dict,
                transport: str | None = None, traffic: dict | None = None, profiling: bool = False) -> str:
        """
        Save metrics and plots in the folder of the run (last_run_path), and log the summary.
        :param reports: the ClientReport of every client
        :param algorithm: name and parameters, see RunStore
        :return: folder of the run
        """
        evaluations = {report.client_id: report for report in reports}
        class_names = self._class_names or [str(i) for i in range(reports[0].cm_federated.shape[-1])]
        processed = MetricsCalculator(algorithm['name'], self.number_rounds, class_names).process(evaluations)
        store = RunStore(results_dir=self.results_dir, algorithm=algorithm, number_clients=self.number_clients,
                         number_rounds=self.number_rounds, tag=self._run_tag, metadata=self._run_metadata,
                         run_config=self._run_config, architecture=architecture)
        self.last_run_path = store.save(processed, evaluations, settings, timing=timing, transport=transport,
                                        traffic=traffic)
        ResultsLogger(logger=self.logger).log_summary(processed)
        if self._evaluation_plots_enabled:
            PlotGenerator(algorithm['name'], class_names, self.number_rounds, output_dir=store.plots_dir).plot_all(
                processed, evaluations, profiling)
        return self.last_run_path
