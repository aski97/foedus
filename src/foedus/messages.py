"""
Messages exchanged by server and clients, independent of how they travel (see the transport package).

Each round the server sends a GlobalModel to every client and receives a ClientUpdate; at the end it sends the
FinalModel and receives a ClientReport with the client's evaluations.
"""
from dataclasses import dataclass
from enum import StrEnum

import numpy as np


def client_sort_key(client_id: int | str) -> tuple:
    """Order of the client ids: numeric ids first in numeric order (2 < 10), then anything else as string."""
    try:
        return 0, int(client_id), ""
    except (TypeError, ValueError):
        return 1, 0, str(client_id)


def arrays_bytes(message) -> int:
    """Bytes of the arrays in a message: about the size of its payload, if it were transmitted."""
    values = [item for value in vars(message).values() for item in (value if isinstance(value, list) else [value])]
    return sum(value.nbytes for value in values if isinstance(value, np.ndarray))


class LocalUpdate(StrEnum):
    """Local update a client performs in each round, requested by the server's aggregation algorithm."""
    TRAIN = 'train'        # train all the weights for the client epochs, send the model
    GRADIENT = 'gradient'  # no training: send the gradient over all local data at the received model
    FEDREP = 'fedrep'      # keep a personal head; train head then base; send only the base


@dataclass
class GlobalModel:
    """Server -> client, every round: evaluate this model, then run the local update starting from it."""
    weights: list
    # first round only
    instructions: dict | None = None  # local update of the aggregation algorithm
    architecture: dict | None = None  # description of the server's model, to check that the client has the same


@dataclass
class ClientUpdate:
    """Client -> server, every round: result of the local update."""
    client_id: int | str
    weights: list
    gradients: list | None  # only with LocalUpdate.GRADIENT
    n_training_samples: int
    evaluation: tuple[float, float]  # (accuracy, loss) of the received model on the client's test or validation data
    settings: dict | None = None  # first round only: how this client trains, saved with the results
    # cost of the round, None if the client does not measure it
    training_time_s: float | None = None    # local update, without the evaluations
    evaluation_time_s: float | None = None  # evaluations of the received and of the locally trained model


@dataclass
class FinalModel:
    """Server -> client, after the last round: evaluate the final model and report."""
    weights: list


@dataclass
class ClientReport:
    """Client -> server, at the end: evaluations of every model."""
    client_id: int | str
    global_evaluations: np.ndarray  # (rounds + 1, 2): [accuracy, loss] of every global model, initial included
    local_evaluations: np.ndarray   # (rounds, 2): [accuracy, loss] of every locally trained model
    global_confusion_matrices: np.ndarray  # (rounds + 1, classes, classes), normalized
    local_confusion_matrices: np.ndarray   # (rounds, classes, classes), normalized
    peak_memory_mb: float | None = None  # of the client's process, None if it is shared with the server
