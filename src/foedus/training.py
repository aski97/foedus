"""Training configuration and training loop, shared by the clients and by centralized learning."""
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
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


def validation_split(client_id: int | str, data: tuple, fold: int, folds: int) -> tuple:
    """
    Data of a client for a run that must not look at the test data: the training data is divided into `folds` parts
    with the same proportions of the classes, part number `fold` takes the place of the test data and the others are
    the training data. The parts are always the same, so different configurations and seeds can be compared.
    """
    x, _, y, _ = check_dataset(data)
    labels = y.argmax(axis=1)
    largest_class = np.bincount(labels).max()
    if largest_class < folds:
        raise ValueError(f"The training data of client {client_id} cannot be divided into {folds} validation folds: "
                         f"its largest class has {largest_class} samples")
    parts = StratifiedKFold(folds, shuffle=True, random_state=0).split(x, labels)
    training, validation = list(parts)[fold]
    return x[training], x[validation], y[training], y[validation]


def regularization_loss(model: keras.Model):
    """
    Sum of the regularization penalties declared in the model (kernel_regularizer, activity_regularizer, ...).
    Keras adds them to the loss only inside model.fit(), so custom training loops must add them to the objective
    they differentiate. The loops still report the data loss alone, comparable across models.
    """
    return tf.add_n(model.losses) if model.losses else 0.0


def shuffle_together(rng: np.random.RandomState, x: np.ndarray, y: np.ndarray) -> tuple:
    """The samples and their labels in a new random order."""
    indices = np.arange(len(x))
    rng.shuffle(indices)
    return x[indices], y[indices]


class ModelTrainer:
    """Trains and evaluates one model. The steps are compiled once, so one trainer must be kept for the whole run."""

    def __init__(self, model: keras.Model, config: TrainingConfig):
        self._model = model
        self._config = config
        self._train_steps = {}  # compiled train step per set of trained variables
        self._gradient_step = None
        # compiled per instance (a tf.function on a method would be shared and retraced by every trainer)
        self._test_step = tf.function(lambda x: model(x, training=False), reduce_retracing=True)

    def _batches(self, *arrays):
        size = self._config.batch_size
        for start in range(0, len(arrays[0]), size):
            yield tuple(array[start:start + size] for array in arrays)

    def _get_train_step(self, variables: list):
        """
        Compiled optimization step that updates only `variables` and returns the predictions, so the caller
        never runs the model again in eager mode. reduce_retracing: the last, smaller batch does not trigger a new
        trace. One step is compiled and cached per set of variables.
        """
        key = tuple(id(v) for v in variables)
        if key not in self._train_steps:
            model, loss_fn = self._model, self._config.loss

            @tf.function(reduce_retracing=True)
            def train_step(x, y):
                with tf.GradientTape() as tape:
                    predictions = model(x, training=True)
                    objective = loss_fn(y, predictions) + regularization_loss(model)
                gradients = tape.gradient(objective, variables)
                model.optimizer.apply_gradients(zip(gradients, variables))
                return predictions

            self._train_steps[key] = train_step
        return self._train_steps[key]

    def _metrics(self, y: np.ndarray, predictions) -> tuple[float, float]:
        """(accuracy, loss): means over the samples, not over the batches."""
        metric = self._config.create_metric()
        metric.update_state(y, predictions)
        return float(metric.result()), float(self._config.loss(y, predictions))

    def train_epoch(self, x: np.ndarray, y: np.ndarray, variables: list | None = None) -> tuple[float, float]:
        """
        One pass over the data in the given order.
        :param variables: the only ones updated by the optimizer (default: all the trainable ones)
        :return: (accuracy, loss) of the predictions made while training
        """
        train_step = self._get_train_step(self._model.trainable_variables if variables is None else variables)
        predictions = [train_step(x_batch, y_batch) for x_batch, y_batch in self._batches(x, y)]
        return self._metrics(y, tf.concat(predictions, axis=0))

    def full_gradient(self, x: np.ndarray, y: np.ndarray) -> list:
        """
        Average gradient of the loss over ALL the data at the current model, without updating it.
        Returns one entry per array of model.get_weights(): the gradient, or None for non-trainable arrays.
        Per-batch mean gradients are weighted by the batch size, so the result is the mean over all samples
        (identical to the full-batch gradient, except for layers that depend on the batch, such as
        BatchNormalization, whose statistics are computed per mini-batch: batches keep memory bounded).
        """
        variables = self._model.trainable_variables
        if self._gradient_step is None:
            model, loss_fn = self._model, self._config.loss

            @tf.function(reduce_retracing=True)
            def gradient_step(x, y):
                with tf.GradientTape() as tape:
                    loss_value = loss_fn(y, model(x, training=True)) + regularization_loss(model)
                gradients = tape.gradient(loss_value, variables)
                # dense gradients: IndexedSlices (e.g. Embedding) become tensors, None (variable unused by the
                # loss) becomes zeros
                return [tf.zeros_like(v) if g is None else tf.convert_to_tensor(g)
                        for g, v in zip(gradients, variables)]

            self._gradient_step = gradient_step

        total = [np.zeros(v.shape, dtype=np.float64) for v in variables]
        for x_batch, y_batch in self._batches(x, y):
            for acc, grad in zip(total, self._gradient_step(x_batch, y_batch)):
                acc += grad.numpy() * len(x_batch)
        by_variable = {id(v): (acc / len(x)).astype(np.float32) for v, acc in zip(variables, total)}
        return [by_variable.get(id(v)) for v in self._model.weights]

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float, np.ndarray]:
        """
        :return: accuracy, loss and confusion matrix (normalized over the true classes, rounded to two decimals)
        """
        predictions = tf.concat([self._test_step(x_batch) for x_batch, in self._batches(x)], axis=0).numpy()
        matrix = confusion_matrix(np.argmax(y, axis=1), np.argmax(predictions, axis=1), normalize="true",
                                  labels=list(range(y.shape[1])))
        return *self._metrics(y, predictions), np.round(matrix, 2)
