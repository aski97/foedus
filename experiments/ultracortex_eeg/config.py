"""Configurations of the Ultracortex experiment: choose one with `server.py --config NAME`."""
from tensorflow import keras

from foedus import RunConfig, TrainingConfig
from model import build_model

BASE = RunConfig(
    training=TrainingConfig(
        model=build_model,
        optimizer=keras.optimizers.Adam(keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=0.003, decay_steps=10000, decay_rate=0.9, staircase=True)),
        loss=keras.losses.CategoricalCrossentropy(),
        batch_size=32,
    ),
    number_clients=6,
    number_rounds=8,
    local_epochs=50,
    seed=1,
)

CONFIGS = {
    'FedAvg': BASE,
}

# As long as the federation: number_rounds * local_epochs epochs. Another length: replace(BASE, number_rounds=...)
CENTRALIZED = BASE
