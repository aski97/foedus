import json
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np

from foedus import RunConfig
from foedus.centralized import CentralizedLearning
from foedus.results.store import load_result
from foedus.transport import InProcessTransport
from tests.clients import slow_evaluations, tiny_config, tiny_data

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

    def test_validation_fold_is_the_one_of_the_federation(self):
        config = replace(CONFIG, validation_fold=2)
        data = {i: tiny_data(i) for i in range(2)}
        clients = [config.create_client(i, data[i]) for i in data]
        federated = self.run_and_load(config.create_server('FedAvg'), InProcessTransport(clients))
        centralized = self.run_and_load(CentralizedLearning(config, data))
        np.testing.assert_array_equal(centralized['clients_loss'][:, 0], federated['clients_loss'][:, 0])
        on_test = self.run_and_load(CentralizedLearning(CONFIG, data))
        self.assertFalse(np.array_equal(centralized['clients_loss'][:, 0], on_test['clients_loss'][:, 0]))

    def test_only_the_number_of_epochs_matters_not_how_they_are_divided_in_rounds(self):
        final = [self.run_and_load(CentralizedLearning(replace(CONFIG, number_rounds=rounds, local_epochs=epochs),
                                                       unequal_data()))['clients_loss'][:, -1]
                 for rounds, epochs in ((2, 3), (6, 1))]
        np.testing.assert_array_equal(*final)

    def test_model_does_not_depend_on_how_the_training_data_is_divided_among_the_clients(self):
        (x_a, test_a, y_a, labels_a), (x_b, test_b, y_b, labels_b) = tiny_data(0), tiny_data(1)
        x, y = np.concatenate([x_a, x_b]), np.concatenate([y_a, y_b])
        final = [self.run_and_load(CentralizedLearning(CONFIG, {
            0: (x[:n], test_a, y[:n], labels_a), 1: (x[n:], test_b, y[n:], labels_b)}))['clients_loss'][:, -1]
                 for n in (len(x_a), 10)]
        np.testing.assert_array_equal(*final)

    def test_run_is_saved_as_centralized(self):
        run = CentralizedLearning(CONFIG, unequal_data())
        run.set_results_dir(self.results_dir)
        path = run.run()
        self.assertTrue(path.endswith('_Centralized_2r_2c'))
        config = json.load(open(os.path.join(path, 'config.json')))
        self.assertEqual((config['algorithm']['name'], config['run_config']['local_epochs']), ('Centralized', 3))
        self.assertNotIn('algorithm', config['run_config'])  # no aggregation took place
        self.assertTrue(os.listdir(os.path.join(path, 'plots')))

    def test_costs_are_those_of_the_whole_run(self):
        data = unequal_data()
        with slow_evaluations(0.4):
            result = self.run_and_load(CentralizedLearning(CONFIG, data))
        self.assertGreaterEqual(result['costs']['evaluation_time_s'][-1], 0.8)  # on both clients
        self.assertLess(result['costs']['training_time_s'][-1], 0.8)  # the first round also compiles the model
        totals = result['config']['costs']
        for name in ('training_time_s', 'evaluation_time_s'):
            self.assertEqual(result['costs'][name].shape, (CONFIG.number_rounds,))
            self.assertTrue((result['costs'][name] > 0).all())
            self.assertAlmostEqual(totals[name], result['costs'][name].sum(), places=3)
        self.assertGreater(totals['peak_memory_mb'], 0)
        # no client trains and nothing is exchanged: only the size of the data to collect is known
        self.assertTrue(all(costs is None for costs in result['clients_costs'].values()))
        x_train, _, y_train, _ = data[1]
        self.assertEqual(result['config']['clients']['1']['training_data_bytes'], x_train.nbytes + y_train.nbytes)

    def test_confusion_matrix_is_the_one_of_the_final_model(self):
        x_train, x_test, y_train, y_test = tiny_data(0)
        result = self.run_and_load(CentralizedLearning(replace(CONFIG, number_clients=1),
                                                       {0: (x_train, x_test, y_train, y_test)}))
        correct = np.diag(result['confusion_matrix']) @ y_test.mean(axis=0)  # rows normalized by class
        self.assertAlmostEqual(correct, result['accuracy'][-1], delta=0.01)  # the matrix is rounded
        self.assertNotAlmostEqual(result['accuracy'][0], result['accuracy'][-1], delta=0.02)

    def test_wrong_number_of_class_names_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "2 names, but the model has 3 classes"):
            CentralizedLearning(CONFIG, unequal_data(), class_names=['a', 'b']).run()

    def test_missing_clients_are_reported(self):
        with self.assertRaisesRegex(ValueError, "2 clients, the data 1"):
            CentralizedLearning(CONFIG, {0: tiny_data(0)})


if __name__ == '__main__':
    unittest.main()
