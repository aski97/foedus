"""Small clients and servers (random data, tiny models) shared by the tests."""
import os

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
from tensorflow import keras

from foedus import FederatedClient, FederatedServer, TrainingConfig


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
                           epochs=2)


def prepared_client(instructions=None, **kwargs):
    """Seeded client ready for a local update, as after the first message of the server."""
    client = tiny_client(**kwargs)
    client.enable_op_determinism(seed=0)
    client.prepare()
    if instructions:
        client._set_local_update(instructions)
    return client


def tiny_server(number_clients, number_rounds):
    """Server for tiny_client: same model, 3 classes."""
    return FederatedServer(tiny_model, number_clients, number_rounds, class_names=['a', 'b', 'c'])
