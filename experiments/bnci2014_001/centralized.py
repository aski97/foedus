import numpy as np

from foedus.centralized import CentralizedLearning
from config import BASE, CENTRALIZED_EPOCHS
from data import SUBJECTS, load_subject
from model import CLASSES


def load_dataset() -> tuple:
    """Union of the clients' splits: the centralized upper bound of the federated setting."""
    parts = [load_subject(subject) for subject in SUBJECTS]
    return tuple(np.concatenate([p[i] for p in parts], axis=0) for i in range(4))


if __name__ == "__main__":
    centralized_model = CentralizedLearning(BASE.training, load_dataset(), epochs=CENTRALIZED_EPOCHS,
                                            class_names=CLASSES)
    centralized_model.enable_op_determinism()
    centralized_model.enable_profiling(False)
    centralized_model.enable_evaluations_plots(True)

    centralized_model.run()
