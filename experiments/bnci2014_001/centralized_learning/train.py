import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # experiment folder: data, model
from data import SUBJECTS, load_subject
from model import CLASSES, TRAINING_CONFIG
from foedus.centralized import CentralizedLearning


def load_dataset() -> tuple:
    """Union of the clients' splits: the centralized upper bound of the federated setting."""
    parts = [load_subject(subject) for subject in SUBJECTS]
    return tuple(np.concatenate([p[i] for p in parts], axis=0) for i in range(4))


if __name__ == "__main__":
    centralized_model = CentralizedLearning(TRAINING_CONFIG, load_dataset(), epochs=20, class_names=CLASSES)
    centralized_model.enable_op_determinism()
    centralized_model.enable_profiling(False)
    centralized_model.enable_evaluations_plots(True)

    centralized_model.run()
