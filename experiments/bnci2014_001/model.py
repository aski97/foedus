"""Model and training settings of the BNCI2014_001 experiment, shared by clients, server and centralized baseline."""
from tensorflow import keras

from foedus import TrainingConfig

N_FEATURES = 253  # tangent-space vector of a 22x22 covariance matrix: 22 * 23 / 2
CLASSES = ['left', 'right']


def build_model() -> keras.Model:
    """
    Multinomial logistic regression on the tangent-space features, the standard classifier for them
    (Barachant et al.). The features are a vectorized symmetric matrix, so neighbouring values have no
    temporal or spatial order for a convolution to exploit; on validation data a linear model also beats MLPs.
    """
    return keras.Sequential([
        keras.Input(shape=(N_FEATURES,)),
        keras.layers.Dense(len(CLASSES), activation='softmax', kernel_regularizer=keras.regularizers.L2(1e-3)),
    ])


TRAINING_CONFIG = TrainingConfig(
    model=build_model,
    optimizer=keras.optimizers.SGD(learning_rate=0.01),
    loss=keras.losses.CategoricalCrossentropy(),
)
