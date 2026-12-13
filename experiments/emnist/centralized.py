import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np

from foedus.centralized import CentralizedLearning
from config import BASE, CENTRALIZED_EPOCHS
from data import describe_source, load_client_data
from model import CLASSES


def load_dataset() -> tuple:
    """Union of the data of the same clients used in the federated simulation."""
    print(f"Data source: {describe_source()}")
    parts = [load_client_data(i, BASE.number_clients) for i in range(BASE.number_clients)]
    return tuple(np.concatenate([p[k] for p in parts], axis=0) for k in range(4))


if __name__ == "__main__":
    centralized_model = CentralizedLearning(BASE.training, load_dataset(), epochs=CENTRALIZED_EPOCHS,
                                            class_names=CLASSES)
    centralized_model.enable_op_determinism()
    centralized_model.enable_profiling(True)
    centralized_model.enable_evaluations_plots(True)
    centralized_model.run()
