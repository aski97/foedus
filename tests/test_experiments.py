"""The experiments can run: their configurations and, where the data is in the repository, their clients."""
import contextlib
import importlib.util
import os
import sys
import tempfile
import unittest
from dataclasses import replace

import numpy as np
from tensorflow import keras

from foedus.results.store import load_result
from foedus.transport import InProcessTransport

EXPERIMENTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments')
MODULES = ('client', 'config', 'data', 'model')  # the same names in every experiment


@contextlib.contextmanager
def experiment(name):
    """Function that imports the modules of an experiment, as for a program started from its folder."""
    def forget():
        for module in MODULES:
            sys.modules.pop(module, None)

    sys.path.insert(0, os.path.join(EXPERIMENTS, name))
    forget()
    try:
        yield importlib.import_module
    finally:
        forget()
        sys.path.pop(0)


def random_data(input_shape, n_classes, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(24, *input_shape)).astype('float32')
    y = keras.utils.to_categorical(np.arange(24) % n_classes, n_classes)
    return x[:16], x[16:], y[:16], y[16:]


class TestExperiments(unittest.TestCase):

    def run_experiment(self, config_name, config, clients):
        server = config.create_server(config_name)
        server.enable_evaluations_plots(False)
        with tempfile.TemporaryDirectory() as tmp:
            server.set_results_dir(tmp)
            self.assertTrue(np.isfinite(load_result(server.run(InProcessTransport(clients)))['loss']).all())

    def check_configurations(self, name):
        """Every configuration completes a round, with random data."""
        with experiment(name) as load:
            configs, n_classes = load('config').CONFIGS, len(load('model').CLASSES)
            for config_name, config in configs.items():
                with self.subTest(config=config_name):
                    config = replace(config, number_clients=2, number_rounds=1, local_epochs=1)
                    shape = config.training.model().input_shape[1:]
                    clients = [config.create_client(i, random_data(shape, n_classes, i)) for i in range(2)]
                    self.run_experiment(config_name, config, clients)

    def check_client(self, name, client_id):
        """A client of the experiment completes a round with its own data."""
        with experiment(name) as load:
            config = replace(load('config').BASE, number_clients=1, number_rounds=1, local_epochs=1)
            self.run_experiment('FedAvg', config, [load('client').make_client(client_id, config)])

    def test_emnist(self):  # its data is not in the repository
        self.check_configurations('emnist')

    def test_bnci2014_001(self):
        self.check_configurations('bnci2014_001')
        self.check_client('bnci2014_001', 1)

    def test_ultracortex_eeg(self):
        self.check_configurations('ultracortex_eeg')

    @unittest.skipUnless(importlib.util.find_spec('pyriemann'), "needs the eeg extra")
    def test_ultracortex_eeg_client(self):
        self.check_client('ultracortex_eeg', 0)


if __name__ == '__main__':
    unittest.main()
