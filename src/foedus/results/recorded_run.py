"""What a federated and a centralized run have in common: how their results are named, saved and plotted."""
import logging
import os
import sys

from .completed_run import CompletedRun
from .plots import PlotGenerator
from .store import save_run
from .summary import RunSummary


class RecordedRun:
    """A training whose results are saved as a run: base of FederatedServer and CentralizedLearning."""

    def __init__(self, number_clients: int, number_rounds: int, class_names: list[str] | None = None):
        self.number_clients = number_clients
        self.number_rounds = number_rounds
        self._class_names = class_names
        self._evaluation_plots_enabled = True
        # results: <results_dir>/runs/<timestamp>_<id>_<configuration or algorithm>_<rounds>r_<clients>c[_tag]/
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

    def _check_class_names(self, model) -> None:
        """Called before the training: wrong names would be visible only in the plots, at the end of the run."""
        output_shape = getattr(model, 'output_shape', None)  # unknown for subclassed models
        if self._class_names and output_shape and len(self._class_names) != output_shape[-1]:
            raise ValueError(f"class_names has {len(self._class_names)} names, but the model has {output_shape[-1]} "
                             f"classes")

    def _record(self, clients: dict, algorithm: dict, timing: dict, architecture: dict,
                **details) -> None:
        """
        Save the results and the plots in the folder of the run (last_run_path), and log the summary.
        The parameters are the ones of CompletedRun, also those in `details`.
        """
        classes = len(next(iter(clients.values())).confusion_matrix)
        run = CompletedRun(algorithm=algorithm, clients=clients, timing=timing, architecture=architecture,
                           class_names=self._class_names or [str(i) for i in range(classes)],
                           run_config=self._run_config, metadata=self._run_metadata, **details)
        self.last_run_path = save_run(run, self.results_dir, self._run_tag)
        summary = RunSummary(self.logger)
        summary.log_summary(run)
        summary.log_costs(run)
        if self._evaluation_plots_enabled:
            PlotGenerator(os.path.join(self.last_run_path, "plots")).plot_all(run)
