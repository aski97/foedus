import contextlib
import io
import json
import os
import tempfile
import unittest

import numpy as np

from foedus.results.cli import compare, main, show
from foedus.results.store import save_run
from tests.clients import tiny_client_result, tiny_completed_run


def result(name, rounds, clients=2, accuracy=0.5, algorithm='FedAvg'):
    return {'name': name, 'summary': {'final_accuracy': accuracy, 'final_loss': 1.0, 'best_accuracy': accuracy,
                                      'best_accuracy_round': rounds},
            'config': {'number_rounds': rounds, 'number_clients': clients, 'algorithm': {'name': algorithm}}}


class TestCompare(unittest.TestCase):

    def test_centralized_baseline_is_compared_whatever_its_length(self):
        benchmarks = [result('same_length', 8), result('other_length', 4),
                      result('baseline', 4, algorithm='Centralized'),
                      result('baseline_other_clients', 4, clients=3, algorithm='Centralized')]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            compare(result('run', 8), benchmarks, use_all=False)
        compared = [line.split()[1] for line in output.getvalue().splitlines() if line.startswith('  vs ')]
        self.assertEqual(sorted(compared), ['baseline', 'same_length'])

    def test_validation_run_is_not_compared_with_the_benchmarks(self):
        run = result('run', 8)
        run['config']['run_config'] = {'evaluated_on': 'validation fold 0 of 4'}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            compare(run, [result('same_length', 8)], use_all=True)
        self.assertIn('validation data', output.getvalue())
        self.assertNotIn(' vs ', output.getvalue())


class TestCombineCommand(unittest.TestCase):

    def test_command_writes_the_combined_run(self):
        with tempfile.TemporaryDirectory() as folder:
            runs = [save_run(tiny_completed_run({1: tiny_client_result()}), folder) for _ in range(2)]
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(['combine', *runs, os.path.join(folder, 'combined')])
            self.assertIn('Combined in', output.getvalue())
            self.assertTrue(os.path.isfile(os.path.join(folder, 'combined', 'config.json')))


class TestShow(unittest.TestCase):

    def show_clients(self, config):
        with tempfile.TemporaryDirectory() as folder:
            os.makedirs(os.path.join(folder, 'clients'))
            for metric in ('accuracy', 'loss'):
                np.save(os.path.join(folder, f'{metric}.npy'), [0.0, 0.5])
                np.save(os.path.join(folder, 'clients', f'{metric}.npy'), [[0.0, 0.25], [0.0, 0.75]])
            with open(os.path.join(folder, 'config.json'), 'w') as f:
                json.dump(config, f)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                show(folder, rounds=None, per_client=True)
        return output.getvalue().splitlines()[-2:]

    def test_clients_are_shown_with_their_ids(self):
        first, second = self.show_clients({'clients': {'3': {}, '7': {}}})
        self.assertIn('client 3, accuracy 0.2500', first)
        self.assertIn('client 7, accuracy 0.7500', second)

    def test_position_is_not_shown_as_an_id_when_the_ids_are_not_saved(self):
        first, _ = self.show_clients({})
        self.assertIn('position 1 (id not saved), accuracy 0.2500', first)


if __name__ == '__main__':
    unittest.main()
