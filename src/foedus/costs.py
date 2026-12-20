"""Cost of a federation: time and traffic of every client in every round, and memory of the clients."""
import math
import sys

import numpy as np

from .messages import ClientUpdate

TIME_COSTS = ('training_time_s', 'evaluation_time_s')
# measured for every client and round, and saved in clients/<name>.npy
ROUND_COSTS = (*TIME_COSTS, 'bytes_to_client', 'bytes_from_client')


def peak_memory_mb() -> float | None:
    """Maximum memory used by this process since it started, None where it is not available (Windows)."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (ImportError, OSError):  # a missing measure never stops a client
        return None
    return round(peak / (1024 ** 2 if sys.platform == 'darwin' else 1024), 1)  # bytes on macOS, KB on Linux


def valid_measure(value) -> float | None:
    """A measure sent by a client, None if it is missing or makes no sense: a wrong measure must not stop the run."""
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def total_cost(values: np.ndarray) -> float | None:
    """Sum over the rounds in which the cost was measured, None if it never was."""
    return None if np.isnan(values).all() else float(np.nansum(values))


class RoundCosts:
    """Collects ROUND_COSTS on the server during a run. A cost that a client does not report is NaN."""

    def __init__(self, clients: list):
        """:param clients: the ClientProxy of every client, whose traffic is counted from now on"""
        self._clients = clients
        self._client_ids = []  # in the order of the clients, known from their first update
        self._traffic = self._read_traffic()
        self._rounds = []  # one array (clients, costs) per round

    def _read_traffic(self) -> np.ndarray:
        """Bytes exchanged so far, shape (clients, 2): None becomes NaN."""
        return np.array([(client.bytes_to_client, client.bytes_from_client) for client in self._clients], dtype=float)

    def add_round(self, updates: list[ClientUpdate]) -> None:
        """:param updates: of the round that has just ended, in the order of the clients"""
        self._client_ids = [update.client_id for update in updates]
        traffic = self._read_traffic()
        times = np.array([(valid_measure(update.training_time_s), valid_measure(update.evaluation_time_s))
                          for update in updates], dtype=float)
        self._rounds.append(np.concatenate([times, traffic - self._traffic], axis=1))
        self._traffic = traffic

    def of_client(self, client_id: int | str) -> dict[str, np.ndarray]:
        """{cost: one value per round} of a client."""
        position = self._client_ids.index(client_id)
        return dict(zip(ROUND_COSTS, np.array([costs[position] for costs in self._rounds]).T))
