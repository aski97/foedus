"""Model of the Ultracortex experiment. How it is trained is in config.py."""
from tensorflow import keras
from keras.regularizers import l2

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
