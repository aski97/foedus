import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.preprocessing import StandardScaler

from foedus.centralized import CentralizedLearning
from config import BASE, CENTRALIZED_EPOCHS, CENTRALIZED_TRAINING
from data import DATASET_DIR
from model import CLASSES


def load_dataset() -> tuple:
    x_train_all = []
    y_train_all = []
    x_test_all = []
    y_test_all = []

    for i in range(BASE.number_clients):

        path_dataset = os.path.join(DATASET_DIR, str(i))

        x_train = np.load(f"{path_dataset}/x_train.npy")
        x_test = np.load(f"{path_dataset}/x_test.npy")
        y_train = np.load(f"{path_dataset}/y_train.npy")
        y_test = np.load(f"{path_dataset}/y_test.npy")

        x_train_all.append(x_train)
        y_train_all.append(y_train)
        x_test_all.append(x_test)
        y_test_all.append(y_test)

    x_train_all = np.concatenate(x_train_all, axis=0)
    y_train_all = np.concatenate(y_train_all, axis=0)
    x_test_all = np.concatenate(x_test_all, axis=0)
    y_test_all = np.concatenate(y_test_all, axis=0)

    print(f"Samples: {len(y_train_all)}, {len(y_test_all)}")

    # Per-channel standardization with the training statistics
    scaler = StandardScaler()
    x_train_all = scaler.fit_transform(x_train_all.reshape(-1, x_train_all.shape[-1])).reshape(x_train_all.shape)
    x_test_all = scaler.transform(x_test_all.reshape(-1, x_test_all.shape[-1])).reshape(x_test_all.shape)

    cov_estimator = Covariances(estimator='lwf')
    x_train_cov = cov_estimator.fit_transform(x_train_all)
    x_test_cov = cov_estimator.transform(x_test_all)

    ts = TangentSpace()
    x_train_ts = ts.fit_transform(x_train_cov)
    x_test_ts = ts.transform(x_test_cov)

    return x_train_ts, x_test_ts, y_train_all, y_test_all


if __name__ == "__main__":
    centralized_model = CentralizedLearning(CENTRALIZED_TRAINING, load_dataset(), epochs=CENTRALIZED_EPOCHS,
                                            class_names=CLASSES)
    centralized_model.enable_op_determinism()
    centralized_model.enable_profiling(False)
    centralized_model.enable_evaluations_plots(True)

    centralized_model.run()
