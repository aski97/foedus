import json
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np
from tensorflow import keras

from foedus import RunConfig
from foedus.aggregation import FedAvg, FedAvgMomentum
from foedus.compatibility import describe_model
from foedus.results.store import load_result, promote_run
from foedus.training import validation_split
from foedus.transport import InProcessTransport
from tests.clients import tiny_config, tiny_data, tiny_model, tiny_server

BASE = RunConfig(training=tiny_config(), number_clients=2, number_rounds=2, local_epochs=2, seed=0)


class TestRunConfig(unittest.TestCase):

    def run_configuration(self, config, name):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        server = config.create_server(name)
        server.enable_evaluations_plots(False)
        server.set_results_dir(tmp.name)
        clients = [config.create_client(i, tiny_data(i)) for i in range(config.number_clients)]
        with self.assertLogs('foedus.server', 'INFO') as logs:
            path = server.run(InProcessTransport(clients))
        return path, [line for line in logs.output if ' completed' in line]

    def test_wrong_values_are_reported_when_the_configuration_is_written(self):
        with self.assertRaises(TypeError):
            replace(BASE, algorithm_params={'learning_rat': 0.1})
        for name in ('number_clients', 'number_rounds', 'local_epochs'):
            with self.subTest(name), self.assertRaises(ValueError):
                replace(BASE, **{name: 0})

    def test_every_run_has_its_own_algorithm(self):
        # the momentum of a run must not continue in the next one
        config = replace(BASE, algorithm=FedAvgMomentum, algorithm_params={'beta': 0.5})
        a, b = config.create_server('a').aggregation_algorithm, config.create_server('b').aggregation_algorithm
        self.assertIsNot(a, b)
        self.assertEqual(a.beta, 0.5)
        self.assertIsInstance(BASE.create_algorithm(), FedAvg)

    def test_run_is_saved_with_its_name_configuration_and_model(self):
        path, _ = self.run_configuration(BASE, 'FedAvg_tiny')
        self.assertTrue(path.endswith('_FedAvg_tiny_2r_2c'))
        config = json.load(open(os.path.join(path, 'config.json')))
        saved = config['run_config']
        self.assertEqual((saved['name'], saved['algorithm'], saved['seed'], saved['local_epochs']),
                         ('FedAvg_tiny', 'FedAvg', 0, 2))
        self.assertEqual(config['clients']['0']['local_epochs'], 2)  # what the client did
        self.assertEqual(saved['training']['batch_size'], 8)
        self.assertEqual(json.load(open(os.path.join(path, 'model.json'))),
                         json.loads(json.dumps(describe_model(tiny_model()))))
        self.assertTrue(promote_run(path).endswith('FedAvg_tiny_2r_2c'))

    def test_the_seed_makes_the_results_reproducible(self):
        losses = []
        for other_seed in (1, 2):
            keras.utils.set_random_seed(other_seed)  # the random state left by previous code must not matter
            losses.append(load_result(self.run_configuration(BASE, 'a')[0])['clients_loss'])
        np.testing.assert_array_equal(*losses)

    def test_the_accuracy_known_during_the_run_is_the_one_of_the_results(self):
        path, rounds = self.run_configuration(BASE, 'a')
        result = load_result(path)
        self.assertEqual(len(rounds), 2)
        for i, line in enumerate(rounds):
            self.assertIn(f"accuracy {result['accuracy'][i]:.4f}, loss {result['loss'][i]:.4f}", line)

    def test_clients_with_a_configuration_different_from_the_server_are_reported(self):
        other = replace(BASE, training=tiny_config(batch_size=4))
        server = BASE.create_server('a')
        server.enable_evaluations_plots(False)
        with tempfile.TemporaryDirectory() as tmp, self.assertLogs('foedus.server', 'WARNING') as logs:
            server.set_results_dir(tmp)
            server.run(InProcessTransport([other.create_client(i, tiny_data(i)) for i in range(2)]))
        self.assertIn('batch_size: 4 (client 0, 1), 8 (the server)', logs.output[0])

    def test_wrong_validation_folds_are_reported(self):
        for changes in ({'validation_fold': 4}, {'validation_fold': -1}, {'validation_folds': 1}):
            with self.subTest(changes), self.assertRaises(ValueError):
                replace(BASE, **changes)

    def test_validation_folds_divide_the_training_data_and_never_contain_the_test_data(self):
        data = tiny_data(0)
        def rows(x):
            return {tuple(row) for row in x}
        validation = []
        for fold in range(3):
            x_train, x_validation, y_train, y_validation = validation_split(0, data, fold, folds=3)
            self.assertEqual(rows(x_train) | rows(x_validation), rows(data[0]))
            self.assertFalse(rows(x_train) & rows(x_validation))
            labels = {tuple(x): tuple(y) for x, y in zip(data[0], data[2])}  # every sample keeps its label
            for x, y in zip([*x_train, *x_validation], [*y_train, *y_validation]):
                self.assertEqual(labels[tuple(x)], tuple(y))
            validation += [tuple(row) for row in x_validation]
        self.assertEqual(sorted(validation), sorted(rows(data[0])))  # each sample is in one fold only

    def test_validation_folds_keep_the_proportions_of_the_classes(self):
        y = keras.utils.to_categorical([0] * 12 + [1] * 4, 2)
        x = np.arange(16.).reshape(16, 1)
        for fold in range(4):
            _, _, _, y_validation = validation_split(0, (x, x, y, y), fold, folds=4)
            self.assertEqual(y_validation.sum(axis=0).tolist(), [3, 1])

    def test_client_with_too_few_samples_for_the_folds_is_reported(self):
        y = keras.utils.to_categorical([0, 0, 1, 1], 2)
        x = np.zeros((4, 1))
        with self.assertRaisesRegex(ValueError, "client 7 .* 4 validation folds: its largest class has 2 samples"):
            replace(BASE, validation_fold=0).create_client(7, (x, x, y, y))

    def test_run_with_a_validation_fold_does_not_use_the_test_data(self):
        config = replace(BASE, validation_fold=1)
        x_train, x_test, y_train, y_test = tiny_data(0)
        client = config.create_client(0, (x_train, np.full_like(x_test, np.nan), y_train, y_test))
        self.assertTrue(np.isfinite(client.x_test).all())
        self.assertEqual(len(client.x_train) + len(client.x_test), len(x_train))

    def test_run_with_a_validation_fold_is_marked_and_cannot_become_a_benchmark(self):
        path, _ = self.run_configuration(replace(BASE, validation_fold=1), 'a')
        self.assertTrue(path.endswith('_a_val1_2r_2c'))
        config = json.load(open(os.path.join(path, 'config.json')))
        self.assertEqual(config['run_config']['evaluated_on'], 'validation fold 1 of 4')
        self.assertEqual(config['clients']['0']['evaluated_on'], 'validation fold 1 of 4')
        with self.assertRaisesRegex(ValueError, 'validation data'):
            promote_run(path)

    def test_validation_data_used_only_by_the_clients_is_reported_and_cannot_give_a_benchmark(self):
        server = BASE.create_server('a')
        server.enable_evaluations_plots(False)
        clients = [replace(BASE, validation_fold=0).create_client(i, tiny_data(i)) for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            server.set_results_dir(tmp)
            with self.assertLogs('foedus.server', 'WARNING') as logs:
                path = server.run(InProcessTransport(clients))
            with self.assertRaisesRegex(ValueError, 'validation data'):
                promote_run(path)
        self.assertIn('evaluated_on: validation fold 0 of 4 (client 0, 1), test data (the server)', logs.output[0])

    def test_server_without_training_settings_has_nothing_to_compare_with_the_clients(self):
        server = tiny_server(2, 1)
        server.set_run_config('custom', {'notes': 'no training settings'})
        server.enable_evaluations_plots(False)
        with tempfile.TemporaryDirectory() as tmp, self.assertNoLogs('foedus.server', 'WARNING'):
            server.set_results_dir(tmp)
            server.run(InProcessTransport([BASE.create_client(i, tiny_data(i)) for i in range(2)]))


if __name__ == '__main__':
    unittest.main()
