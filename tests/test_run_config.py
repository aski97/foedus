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
from foedus.transport import InProcessTransport
from tests.clients import tiny_config, tiny_data, tiny_model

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


if __name__ == '__main__':
    unittest.main()
