"""Small clients, servers (random data, tiny models) and results shared by the tests."""
import os
import time
from unittest import mock

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
from tensorflow import keras

from foedus import FederatedClient, FederatedServer, TrainingConfig
from foedus.results.completed_run import ClientResult, CompletedRun
from foedus.training import ModelTrainer


def tiny_data(seed=0):
    """30 training and 10 test samples, 4 features, 3 classes."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(40, 4)).astype('float32')
    y = keras.utils.to_categorical(rng.integers(0, 3, size=40), 3)
    return x[:30], x[30:], y[:30], y[30:]


def tiny_model():
    return keras.Sequential([keras.Input((4,)), keras.layers.Dense(8, activation='relu'),
                             keras.layers.BatchNormalization(), keras.layers.Dense(3, activation='softmax')])


def tiny_model_without_batchnorm():
    """Without batch-dependent layers the size-weighted mean of mini-batch gradients equals the full-batch one."""
    return keras.Sequential([keras.Input((4,)), keras.layers.Dense(8, activation='relu'),
                             keras.layers.Dense(3, activation='softmax')])


def tiny_config(**changes):
    return TrainingConfig(**{'model': tiny_model, 'optimizer': keras.optimizers.Adam(0.01),
                             'loss': keras.losses.CategoricalCrossentropy(), 'batch_size': 8, **changes})


def tiny_client(client_id=0, data=None, **config_changes):
    return FederatedClient(tiny_config(**config_changes), client_id, tiny_data(client_id) if data is None else data,
                           local_epochs=2)


def prepared_client(instructions=None, **kwargs):
    """Seeded client ready for a local update, as after the first message of the server."""
    client = tiny_client(**kwargs)
    client.set_seed(seed=0)
    client.prepare()
    if instructions:
        client._set_local_update(instructions)
    return client


def slow_evaluations(seconds):
    """Context in which every evaluation of a model lasts at least `seconds`, to tell it apart from the training."""
    evaluate = ModelTrainer.evaluate

    def slow(*args):
        time.sleep(seconds)
        return evaluate(*args)

    return mock.patch.object(ModelTrainer, 'evaluate', slow)


def tiny_server(number_clients, number_rounds):
    """Server for tiny_client: same model, 3 classes."""
    return FederatedServer(tiny_model, number_clients, number_rounds, class_names=['a', 'b', 'c'])


def tiny_client_result(accuracy=(0.0, 0.5), confusion_matrix=((1, 0), (0, 1)), **values):
    accuracy = np.array(accuracy)
    return ClientResult(accuracy=accuracy, loss=1 - accuracy, confusion_matrix=np.array(confusion_matrix),
                        settings={}, **values)


def tiny_completed_run(clients):
    """:param clients: {client_id: tiny_client_result(...)}"""
    return CompletedRun(algorithm={'name': 'FedAvg', 'params': {}}, clients=clients, class_names=['a', 'b'],
                        architecture={}, timing={})
