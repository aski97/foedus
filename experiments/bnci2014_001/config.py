"""Configurations of the BNCI2014_001 experiment: choose one with `server.py --config NAME`."""
from dataclasses import replace

from tensorflow import keras

from foedus import RunConfig, TrainingConfig
from foedus.aggregation import (FedAdagrad, FedAdam, FedAvgMomentum, FedMedian, FedMiddleAvg, FedSGD, FedTrimmedMean,
                                FedYogi)
from model import build_model

BASE = RunConfig(
    training=TrainingConfig(
        model=build_model,
        optimizer=keras.optimizers.SGD(learning_rate=0.01),
        loss=keras.losses.CategoricalCrossentropy(),
        batch_size=32,
    ),
    number_clients=9,
    number_rounds=32,
    local_epochs=5,
    seed=1,
)

# Name: algorithm, plus what else changes from BASE (e.g. FedAvg_adam).
# The parameters that are not set here keep the default of foedus, taken from the reference papers.
# FedRep is missing because the model is a single layer: there is no shared representation.
CONFIGS = {
    'FedAvg': BASE,
    'FedSGD': replace(BASE, algorithm=FedSGD),
    'FedMiddleAvg': replace(BASE, algorithm=FedMiddleAvg),
    'FedAvgMomentum': replace(BASE, algorithm=FedAvgMomentum),
    'FedAdagrad': replace(BASE, algorithm=FedAdagrad),
    'FedAdam': replace(BASE, algorithm=FedAdam),
    'FedYogi': replace(BASE, algorithm=FedYogi),
    'FedMedian': replace(BASE, algorithm=FedMedian),
    'FedTrimmedMean': replace(BASE, algorithm=FedTrimmedMean),
}

# As long as the federation: number_rounds * local_epochs epochs. Another length: replace(BASE, number_rounds=...)
CENTRALIZED = BASE
