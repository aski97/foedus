import json
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np
from tensorflow import keras

from foedus import RunConfig
from foedus.centralized import CentralizedLearning
from foedus.results.store import load_result
from foedus.training import ModelTrainer, shuffle_together
from foedus.transport import InProcessTransport
from tests.clients import tiny_config, tiny_data

CONFIG = RunConfig(training=tiny_config(), number_clients=2, number_rounds=2, local_epochs=3, seed=0)


def unequal_data():
    """The second client has 4 test samples instead of 10."""
    x_train, x_test, y_train, y_test = tiny_data(1)
    return {0: tiny_data(0), 1: (x_train, x_test[:4], y_train, y_test[:4])}


class TestCentralizedLearning(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.results_dir = tmp.name

    def run_and_load(self, run, *args):
        run.set_results_dir(self.results_dir)
        run.enable_evaluations_plots(False)
        return load_result(run.run(*args))

    def test_results_have_the_shape_and_the_starting_point_of_the_federation(self):
        data = unequal_data()
        clients = [CONFIG.create_client(i, data[i]) for i in data]
        federated = self.run_and_load(CONFIG.create_server('FedAvg'), InProcessTransport(clients))
        centralized = self.run_and_load(CentralizedLearning(CONFIG, data))
        self.assertEqual(centralized['clients_loss'].shape, federated['clients_loss'].shape)
        # same seed: both evaluate the same initial model on the same clients
        np.testing.assert_array_equal(centralized['clients_loss'][:, 0], federated['clients_loss'][:, 0])
        np.testing.assert_allclose(centralized['loss'], centralized['clients_loss'].mean(axis=0))

    def test_training_is_one_uninterrupted_training_on_all_the_data(self):
        data = unequal_data()
        result = self.run_and_load(CentralizedLearning(CONFIG, data))

        keras.utils.set_random_seed(CONFIG.seed)
        rng = np.random.RandomState(CONFIG.seed)
        trainer = ModelTrainer(CONFIG.training.create_compiled_model(), CONFIG.training)
        x, y = (np.concatenate([data[0][i], data[1][i]]) for i in (0, 2))
        for _ in range(CONFIG.number_rounds * CONFIG.local_epochs):
            x, y = shuffle_together(rng, x, y)
            trainer.train_epoch(x, y)
        self.assertEqual([trainer.evaluate(data[i][1], data[i][3])[1] for i in data],
                         result['clients_loss'][:, -1].tolist())

    def test_length_can_differ_from_the_federation(self):
        shorter = replace(CONFIG, number_rounds=1)
        full = self.run_and_load(CentralizedLearning(CONFIG, unequal_data()))
        short = self.run_and_load(CentralizedLearning(shorter, unequal_data()))
        np.testing.assert_array_equal(short['loss'], full['loss'][:2])  # the first part of the same training

    def test_run_is_saved_as_centralized(self):
        run = CentralizedLearning(CONFIG, unequal_data())
        run.set_results_dir(self.results_dir)
        path = run.run()
        self.assertTrue(path.endswith('_Centralized_2r_2c'))
        config = json.load(open(os.path.join(path, 'config.json')))
        self.assertEqual((config['algorithm']['name'], config['run_config']['local_epochs']), ('Centralized', 3))
        self.assertNotIn('algorithm', config['run_config'])  # no aggregation took place
        self.assertTrue(os.listdir(os.path.join(path, 'plots')))

    def test_missing_clients_are_reported(self):
        with self.assertRaisesRegex(ValueError, "2 clients, the data 1"):
            CentralizedLearning(CONFIG, {0: tiny_data(0)})


if __name__ == '__main__':
    unittest.main()
