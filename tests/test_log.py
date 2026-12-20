import contextlib
import io
import logging
import os
import subprocess
import sys
import unittest

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import tensorflow as tf

from foedus import configure_logging
from foedus import log


class TestConfigureLogging(unittest.TestCase):

    def setUp(self):
        # every test starts as an application that has not configured anything
        foedus_logger, tf_logger = logging.getLogger('foedus'), tf.get_logger()
        saved = (foedus_logger.handlers[:], foedus_logger.level, foedus_logger.propagate, tf_logger.level, log._handler)

        def restore():
            foedus_logger.handlers[:], foedus_logger.level, foedus_logger.propagate, level, log._handler = saved
            tf_logger.setLevel(level)

        self.addCleanup(restore)
        log._handler = None
        root = logging.getLogger()
        self.root_records = []
        root_handler = logging.Handler()
        root_handler.emit = self.root_records.append
        root.addHandler(root_handler)
        self.addCleanup(root.removeHandler, root_handler)

    def configure(self, *args, **kwargs) -> io.StringIO:
        """configure_logging, with the standard error captured."""
        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            configure_logging(*args, **kwargs)
        return output

    def test_the_progress_of_the_run_is_shown_once(self):
        output = self.configure()
        self.configure()  # again: the messages must not be repeated
        logging.getLogger('foedus.server').info('Round 1')
        self.assertEqual(output.getvalue().count('Round 1'), 1)
        self.assertIn('INFO [foedus.server] Round 1', output.getvalue())
        self.assertEqual(self.root_records, [])  # an application that configures the root logger does not repeat it

    def test_the_level_hides_the_less_important_messages(self):
        output = self.configure('WARNING', framework_level='ERROR')
        logging.getLogger('foedus.server').info('Round 1')
        logging.getLogger('foedus.server').warning('Client lost')
        self.assertNotIn('Round 1', output.getvalue())
        self.assertIn('Client lost', output.getvalue())
        self.assertFalse(tf.get_logger().isEnabledFor(logging.WARNING))


class TestImport(unittest.TestCase):

    def test_importing_foedus_configures_nothing_of_the_application(self):
        # a new process: in this one foedus is already imported
        code = ("import logging, os, foedus; "
                "print(len(logging.getLogger().handlers), os.environ['TF_CPP_MIN_LOG_LEVEL'])")
        env = {**os.environ, 'TF_CPP_MIN_LOG_LEVEL': '1'}
        output = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=True)
        self.assertEqual(output.stdout.split(), ['0', '1'])  # no root handler, the TensorFlow level of the user
