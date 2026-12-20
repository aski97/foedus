"""The results of a run, federated or centralized: what is saved, plotted and summarized."""
from dataclasses import dataclass, field

import numpy as np

from ..messages import client_sort_key


@dataclass
class ClientResult:
    """Results of one client. Round 0 is the initial model, so the arrays have one value more than the rounds."""
    accuracy: np.ndarray  # of the global model on the data of the client, one value per round
    loss: np.ndarray
    confusion_matrix: np.ndarray  # of the final model; each row (true class) is normalized, or zero without samples
    settings: dict  # how the client trains and the size of its data
    training_time_s: float = 0.0
    bytes_sent: int | None = None  # by the server to the client; None if the transport does not count them
    bytes_received: int | None = None
    profiling: dict | None = None  # only with the profiling of the clients


@dataclass
class CompletedRun:
    """A run that reached its end. The clients are kept in id order, also in the arrays with one row per client."""
    algorithm: dict  # {'name': ..., 'params': ...}
    clients: dict[int | str, ClientResult]
    class_names: list[str]
    architecture: dict  # description of the model (describe_model)
    timing: dict
    transport: str | None = None  # None without a federation
    run_config: dict | None = None  # the RunConfig as plain values, 'name' included, if the run has one
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.clients = {client_id: self.clients[client_id] for client_id in sorted(self.clients, key=client_sort_key)}

    @property
    def number_clients(self) -> int:
        return len(self.clients)

    @property
    def number_rounds(self) -> int:
        return self.clients_accuracy.shape[1] - 1

    @property
    def clients_accuracy(self) -> np.ndarray:
        """Shape (clients, rounds + 1)."""
        return np.array([client.accuracy for client in self.clients.values()], dtype=float)

    @property
    def clients_loss(self) -> np.ndarray:
        """Shape (clients, rounds + 1)."""
        return np.array([client.loss for client in self.clients.values()], dtype=float)

    @property
    def accuracy(self) -> np.ndarray:
        """Mean over the clients, one value per round."""
        return self.clients_accuracy.mean(axis=0)

    @property
    def loss(self) -> np.ndarray:
        """Mean over the clients, one value per round."""
        return self.clients_loss.mean(axis=0)

    @property
    def confusion_matrix(self) -> np.ndarray:
        """Mean confusion matrix of the final model: each row over the clients that have samples of that class."""
        matrices = np.array([client.confusion_matrix for client in self.clients.values()], dtype=float)
        clients_with_class = matrices.any(axis=2).sum(axis=0)
        return np.round(matrices.sum(axis=0) / np.maximum(clients_with_class, 1)[:, None], 2)
