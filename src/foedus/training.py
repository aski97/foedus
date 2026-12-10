"""Training configuration, and helpers shared by the training loops of the clients and of centralized learning."""
from collections.abc import Callable
from dataclasses import dataclass, field

import tensorflow as tf
from tensorflow import keras


def _clone(keras_object):
    return type(keras_object).from_config(keras_object.get_config())


@dataclass(frozen=True)
class TrainingConfig:
    """
    What is trained and how: shared by the clients of a federation and by the centralized baseline it is compared with.
    A variant for some clients is a copy with other values: dataclasses.replace(config, batch_size=8).
    """
    model: Callable[[], keras.Model]  # builds a new model: the same function given to the server
    optimizer: keras.optimizers.Optimizer
    loss: keras.losses.Loss
    metric: keras.metrics.Metric = field(default_factory=keras.metrics.CategoricalAccuracy)
    batch_size: int = 32

    def create_compiled_model(self) -> keras.Model:
        """New model with its own optimizer: an optimizer has a state, so every client needs a different one."""
        model = self.model()
        model.compile(optimizer=_clone(self.optimizer), loss=self.loss, metrics=[self.create_metric()])
        return model

    def create_metric(self) -> keras.metrics.Metric:
        """New metric with these settings: a metric accumulates its values."""
        return _clone(self.metric)

    def settings(self) -> dict:
        """The training settings as plain values, to save and to compare (the model is not included)."""
        def params(keras_object):
            return {key: value for key, value in keras_object.get_config().items() if key != 'name'}

        return {'optimizer': type(self.optimizer).__name__, 'optimizer_params': params(self.optimizer),
                'loss': type(self.loss).__name__, 'loss_params': params(self.loss),
                'metric': type(self.metric).__name__, 'batch_size': self.batch_size}


def check_dataset(data: tuple) -> tuple:
    """Check that `data` is (x_train, x_test, y_train, y_test) with one-hot encoded labels."""
    x_train, x_test, y_train, y_test = data
    for name, x, y in (('train', x_train, y_train), ('test', x_test, y_test)):
        if y.ndim != 2:
            raise ValueError(f"y_{name} must be one-hot encoded, with shape (samples, classes): got {y.shape}. "
                             f"See keras.utils.to_categorical")
        if len(x) != len(y):
            raise ValueError(f"x_{name} has {len(x)} samples, y_{name} {len(y)}: the order of the data is "
                             f"x_train, x_test, y_train, y_test")
    return x_train, x_test, y_train, y_test


def regularization_loss(model: keras.Model):
    """
    Sum of the regularization penalties declared in the model (kernel_regularizer, activity_regularizer, ...).
    Keras adds them to the loss only inside model.fit(), so custom training loops must add them to the objective
    they differentiate. The loops still report the data loss alone, comparable across models.
    """
    return tf.add_n(model.losses) if model.losses else 0.0
