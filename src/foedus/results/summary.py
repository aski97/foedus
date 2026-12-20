import logging

from ..costs import total_cost
from .completed_run import ClientResult, CompletedRun


class RunSummary:
    """
    Writes the summary of a run in the log: final evaluations and costs of the clients.
    """
    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def log_summary(self, run: CompletedRun) -> None:
        """Logs the performance of the final model."""
        self.logger.info("Average accuracy of the final model: %s", run.accuracy[-1])
        self.logger.info("Average loss of the final model: %s", run.loss[-1])
        self.logger.info("Average Confusion Matrix of the final model (Percentage):\n%s", run.confusion_matrix)

    def log_costs(self, run: CompletedRun) -> None:
        """Logs the total costs of each client, or of the whole run without a federation ("n/a": not measured)."""
        def text(value: float | None, unit: str) -> str:
            return "n/a" if value is None else f"{value:.2f} {unit}"

        def megabytes(size: int | None) -> str:
            return text(None if size is None else size / 1e6, "MB")

        def times_and_memory(source: ClientResult | CompletedRun) -> str:
            return (f"training {text(total_cost(source.costs['training_time_s']), 's')}, "
                    f"evaluation {text(total_cost(source.costs['evaluation_time_s']), 's')}, "
                    f"peak memory {text(source.peak_memory_mb, 'MB')}")

        if run.costs:
            collected = sum(client.training_data_bytes for client in run.clients.values())
            self.logger.info("Costs: %s, training data collected from the clients %s", times_and_memory(run),
                             megabytes(collected))
            return
        self.logger.info("--- Costs of the clients ---")
        for client_id, client in run.clients.items():
            self.logger.info("Client %s: %s, sent to it %s, received from it %s", client_id, times_and_memory(client),
                             megabytes(client.bytes_to_client), megabytes(client.bytes_from_client))
