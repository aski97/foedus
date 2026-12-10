import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import sys

import numpy as np

from foedus.centralized import CentralizedLearning

# data and model of the experiment folder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data import describe_source, load_client_data  # noqa: E402
from model import CLASSES, TRAINING_CONFIG  # noqa: E402

N_CLIENTS = 10


def load_dataset() -> tuple:
    """Union of the data of the same clients used in the federated simulation."""
    print(f"Data source: {describe_source()}")
    parts = [load_client_data(i, num_clients=N_CLIENTS) for i in range(N_CLIENTS)]
    return tuple(np.concatenate([p[k] for p in parts], axis=0) for k in range(4))


if __name__ == "__main__":
    centralized_model = CentralizedLearning(TRAINING_CONFIG, load_dataset(), epochs=40, class_names=CLASSES)
    centralized_model.enable_op_determinism()
    centralized_model.enable_profiling(True)
    centralized_model.enable_evaluations_plots(True)
    centralized_model.run()
