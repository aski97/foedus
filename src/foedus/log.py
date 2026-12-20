"""Messages of foedus and of the machine learning framework it uses, configured from one place."""
import logging

import tensorflow as tf

_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"

_handler = None


def configure_logging(level: int | str = logging.INFO, framework_level: int | str = logging.WARNING) -> None:
    """
    Show the messages of foedus from `level` up (e.g. "INFO": the progress of the run) and those of the machine
    learning framework from `framework_level` up. Meant for applications: without it foedus shows only warnings and
    errors, as any Python library. Calling it again replaces the previous settings.

    foedus writes its messages to the standard error with its own handler and does not pass them to the root logger,
    so they are not repeated by an application that configures it. An application that wants to handle them itself
    does not call this function and configures the "foedus" logger.
    """
    global _handler
    logger = logging.getLogger("foedus")
    if _handler is None:
        _handler = logging.StreamHandler()
        _handler.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(_handler)
    logger.setLevel(level)
    logger.propagate = False
    _configure_tensorflow(framework_level)


def _configure_tensorflow(level: int | str) -> None:
    """
    Level of the Python messages of TensorFlow (e.g. the warnings about functions traced again). Its C++ messages are
    printed while it is imported, before this can run: TF_CPP_MIN_LOG_LEVEL, set in foedus/__init__.py, decides them.
    """
    tf.get_logger().setLevel(level)
