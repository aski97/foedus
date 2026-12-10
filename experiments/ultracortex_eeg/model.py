"""Model and training settings of the Ultracortex experiment, shared by clients, server and centralized baseline."""
from tensorflow import keras
from keras.regularizers import l2

from foedus import TrainingConfig

CLASSES = ['left', 'right']
N_FEATURES = 136  # tangent space of 16-channel covariances: 16 * 17 / 2


def build_model() -> keras.Model:
    """MLP with batch normalization, dropout and L2 regularization."""
    return keras.models.Sequential([
        keras.Input(shape=(N_FEATURES,)),
        keras.layers.Dense(512, activation='relu', kernel_regularizer=l2(0.01)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(256, activation='relu', kernel_regularizer=l2(0.01)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(128, activation='relu', kernel_regularizer=l2(0.01)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(len(CLASSES), activation='softmax')
    ])


TRAINING_CONFIG = TrainingConfig(
    model=build_model,
    optimizer=keras.optimizers.Adam(keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=0.003, decay_steps=10000, decay_rate=0.9, staircase=True)),
    loss=keras.losses.CategoricalCrossentropy(),
)
