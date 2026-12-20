import logging

from .completed_run import CompletedRun


class ResultsLogger:
    """
    Logs final evaluation summaries and client profiling data.
    """
    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def log_summary(self, run: CompletedRun) -> None:
        """Logs the performance of the final model."""
        self.logger.info("Average accuracy of the final model: %s", run.accuracy[-1])
        self.logger.info("Average loss of the final model: %s", run.loss[-1])
        self.logger.info("Average Confusion Matrix of the final model (Percentage):\n%s", run.confusion_matrix)

    def log_client_profiling(self, run: CompletedRun) -> None:
        """Logs the training time of each client and, if it was enabled, its profiling."""
        self.logger.info("--- Client Profiling Data ---")
        for client_id, client in run.clients.items():
            if client.profiling is None:
                self.logger.info("Client %s execution_time=%s s", client_id, client.training_time_s)
                continue
            # the client's input is what the server sent, its output what the server received
            self.logger.info(
                "Profiling Client %s -> input_bytes=%s B | output_bytes=%s B | #instructions=%s | "
                "execution_time=%s s | max_ram_used=%s B | #train_samples=%s | #test_samples=%s",
                client_id, client.bytes_sent, client.bytes_received,
                client.profiling.get('training_n_instructions', 0), client.training_time_s,
                client.profiling.get('max_ram_used', 0), client.profiling.get('train_samples', 0),
                client.profiling.get('test_samples', 0))
        self.logger.info("-----------------------------")
