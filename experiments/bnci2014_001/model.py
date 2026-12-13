"""Model of the BNCI2014_001 experiment. How it is trained is in config.py."""
from tensorflow import keras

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
