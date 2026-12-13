"""Configurations of the EMNIST experiment: choose one with `server.py --config NAME`."""
from dataclasses import replace

from tensorflow import keras

from foedus import RunConfig, TrainingConfig
from foedus.aggregation import (FedAdagrad, FedAdam, FedAvgMomentum, FedMedian, FedMiddleAvg, FedRep, FedSGD,
                                FedTrimmedMean, FedYogi)
from model import build_model

BASE = RunConfig(
    training=TrainingConfig(
        model=build_model,
        optimizer=keras.optimizers.Adam(learning_rate=0.002),
        loss=keras.losses.CategoricalCrossentropy(),
        batch_size=32,
    ),
    number_clients=10,
    number_rounds=8,
    local_epochs=40,
    seed=1,
)

# Name: algorithm, plus what else changes from BASE (e.g. FedAvg_sgd).
# The parameters that are not set here keep the default of foedus, taken from the reference papers.
CONFIGS = {
    'FedAvg': BASE,
    'FedSGD': replace(BASE, algorithm=FedSGD, algorithm_params={'learning_rate': 0.1}),
    'FedMiddleAvg': replace(BASE, algorithm=FedMiddleAvg),
    'FedAvgMomentum': replace(BASE, algorithm=FedAvgMomentum),
    'FedAdagrad': replace(BASE, algorithm=FedAdagrad),
    'FedAdam': replace(BASE, algorithm=FedAdam),
    'FedYogi': replace(BASE, algorithm=FedYogi),
    'FedMedian': replace(BASE, algorithm=FedMedian),
    'FedTrimmedMean': replace(BASE, algorithm=FedTrimmedMean),
    # head = last Dense layer (kernel and bias)
    'FedRep': replace(BASE, algorithm=FedRep, algorithm_params={'n_head_arrays': 2}),
}

# As long as the federation: number_rounds * local_epochs epochs. Another length: replace(BASE, number_rounds=...)
CENTRALIZED = BASE
