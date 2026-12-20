import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
import itertools
import os
import logging

from .completed_run import CompletedRun

# Module-level logger
logger = logging.getLogger(__name__)

class PlotGenerator:
    """
    Generates all evaluation plots of a run and saves them as PNG files in `output_dir`. They are
    not shown (a window would block the end of the run): figures are created without pyplot, so no GUI backend
    is involved, also when the server runs in a thread.
    """
    def __init__(self, output_dir: str):
        self.output_dir = output_dir

    def _finish(self, fig: Figure, name: str):
        """Save the figure as <output_dir>/<name>.png."""
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, f"{name}.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        logger.debug("Saved plot %s", path)

    def plot_all(self, run: CompletedRun):
        """Orchestrator method to generate all plots."""
        logger.info("Generating evaluation plots...")
        try:
            self._plot_metric_per_client('accuracy', run)
            self._plot_metric_per_client('loss', run)

            self._plot_average_metric("accuracy", run.accuracy)
            self._plot_average_metric("loss", run.loss)

            self._plot_confusion_matrix(run.confusion_matrix, run.class_names)

            if any(client.profiling is not None for client in run.clients.values()):
                self._plot_profiling_data('training_n_instructions',
                                            "Total instructions during training",
                                            "# instructions", run)
                self._plot_profiling_data('training_execution_time',
                                            "Total training execution time",
                                            "seconds", run)
                self._plot_profiling_data('max_ram_used',
                                            "Max memory used during training",
                                            "GB", run)

            logger.info("All plots generated.")

        except ImportError:
            logger.warning("matplotlib not installed. Skipping plot generation.")
        except Exception as e:
            logger.error("An error occurred during plot generation: %s", e)

    def _plot_metric_per_client(self, metric_type: str, run: CompletedRun):
        """Plots a given metric (accuracy/loss) over rounds for each client."""
        fig = Figure()
        ax = fig.subplots()
        fig.suptitle(f'{metric_type.capitalize()} on Test Samples (Per-Client)')

        for client_id, client in run.clients.items():
            metric_values = client.accuracy if metric_type == "accuracy" else client.loss
            ax.plot(range(len(metric_values)), metric_values, label=f'Client {client_id}', marker='o')

        ax.set_xlabel('Rounds')
        ax.set_ylabel(metric_type.capitalize())
        ax.legend()
        self._finish(fig, f"{metric_type}_per_client")

    def _plot_average_metric(self, metric_type: str, values: np.ndarray):
        """Plots the average of a metric over the clients, for each round."""
        rounds = list(range(len(values)))
        fig = Figure()
        ax = fig.subplots()
        fig.suptitle(f'Average {metric_type.capitalize()} per Round')
        ax.plot(rounds, values, label='Mean of the clients', marker='o')
        ax.set_xlabel('Rounds')
        ax.set_ylabel(f'{metric_type.capitalize()}')
        ax.legend()
        self._finish(fig, f"{metric_type}_average")

    def _plot_confusion_matrix(self, values: np.ndarray, classes: list):
        """Plots the confusion matrix."""
        fig = Figure()
        ax = fig.subplots()
        image = ax.imshow(values, interpolation='nearest', cmap=colormaps["Reds"])
        ax.set_title('Average Confusion Matrix')
        fig.colorbar(image, ax=ax)
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks, classes, rotation=45)
        ax.set_yticks(tick_marks, classes)

        thresh = values.max() / 2.
        for i, j in itertools.product(range(values.shape[0]), range(values.shape[1])):
            color = "white" if values[i, j] > thresh else "black"
            ax.text(j, i, str(values[i, j]), horizontalalignment="center", color=color)

        ax.set_ylabel('True label')
        ax.set_xlabel('Predicted label')
        fig.tight_layout()
        self._finish(fig, "confusion_matrix")

    def _plot_profiling_data(self, data_type: str, title: str, y_label: str, run: CompletedRun):
        """Generates a stem plot for a given profiling metric."""
        clients = []
        data = []

        fig = Figure()
        ax = fig.subplots()
        ax.set_title(title)

        for client_id, client in run.clients.items():
            clients.append(f"C{client_id}")

            if data_type == "training_execution_time":
                val = client.training_time_s
            else:
                val = (client.profiling or {}).get(data_type, 0)

            if data_type == "max_ram_used":
                val = val / (1024.0 * 1024.0)  # convert from KB to GB

            data.append(val)

        ax.stem(clients, data)
        ax.set_ylabel(y_label)
        self._finish(fig, f"profiling_{data_type}")
