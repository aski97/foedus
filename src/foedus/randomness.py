"""Random state of a party of the run: the server, a client or the centralized baseline."""
import random
import threading
from contextlib import contextmanager

import numpy as np
import tensorflow as tf
from tensorflow import keras

_SCOPE_LOCK = threading.Lock()


class Randomness:
    """
    Everything random in a party. With a seed the party is reproducible:
    - TensorFlow operations are deterministic, from the creation of this object on (a setting of the whole process);
    - `generator` always draws the same numbers (e.g. the order of the training data);
    - code run in `scope()` draws from a state set by the seed (e.g. Keras, which chooses the initial weights and the
      dropout seeds when a model is built).
    Without a seed everything is random.
    """

    def __init__(self, seed: int | None = None):
        self._seed = seed
        self.generator = np.random.RandomState(seed)
        if seed is not None:
            tf.config.experimental.enable_op_determinism()

    @contextmanager
    def scope(self):
        """
        Code run inside draws from the random state of this party, not from the one left by what ran before in the
        process. One scope at a time, so that parties sharing a process can work from different threads. At the end
        the random state of Python and NumPy comes back, so the application keeps its own sequence; the global seed of
        TensorFlow and of keras.random stays set, so random operations without their own seed remain reproducible.
        Without a seed it does nothing.
        """
        if self._seed is None:
            yield
            return
        with _SCOPE_LOCK:
            python_state, numpy_state = random.getstate(), np.random.get_state()
            keras.utils.set_random_seed(self._seed)
            try:
                yield
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
