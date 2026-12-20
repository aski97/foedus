import json
import os
import random
import tempfile
import unittest

import numpy as np

from foedus.results.store import CENTRALIZED, combine_runs, list_results, load_result, save_run
from tests.clients import tiny_client_result, tiny_completed_run


class TestSaveRun(unittest.TestCase):

    def test_equal_runs_that_end_together_are_saved_in_different_folders(self):
        run = tiny_completed_run({1: tiny_client_result()})
        with tempfile.TemporaryDirectory() as results_dir:
            paths = set()
            for _ in range(5):
                random.seed(0)  # as keras.utils.set_random_seed does in runs with the same seed
                paths.add(save_run(run, results_dir))
            self.assertEqual(len(paths), 5)
            self.assertEqual(len(list_results(results_dir, 'runs')), 5)

    def test_name_ends_with_the_size_of_the_run_and_the_tag(self):
        with tempfile.TemporaryDirectory() as results_dir:
            path = save_run(tiny_completed_run({1: tiny_client_result()}), results_dir, tag='lr0.1')
        self.assertTrue(os.path.basename(path).endswith('_FedAvg_1r_1c_lr0.1'), path)


class TestCombineRuns(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = os.path.join(tmp.name, 'combined')
        self.results_dir = tmp.name

    def combine(self, *runs, old_names=None, output=None):
        """
        Combine two CompletedRun.
        :param old_names: {name: old name} of values to rename in the saved config.json, as in older results
        """
        paths = [save_run(run, self.results_dir) for run in runs]
        for path in paths if old_names else ():
            with open(os.path.join(path, 'config.json')) as f:
                text = f.read()
            for name, old_name in old_names.items():
                text = text.replace(f'"{name}"', f'"{old_name}"')
            with open(os.path.join(path, 'config.json'), 'w') as f:
                f.write(text)
        return load_result(combine_runs(*paths, output or self.output))

    def assert_rejected(self, message, *runs):
        with self.assertRaisesRegex(ValueError, message):
            self.combine(*runs)
        self.assertFalse(os.path.exists(self.output))  # nothing was written

    @staticmethod
    def run_lasting(seconds, size=100, memory=700.0):
        run = tiny_completed_run({1: tiny_client_result(costs={'training_time_s': np.array([seconds])},
                                                        bytes_to_client=size, peak_memory_mb=memory)})
        run.timing = {'total_s': seconds + 1, 'wait_clients_s': 0.1, 'federated_s': seconds, 'rounds_s': [seconds]}
        return run

    def test_rounds_of_the_second_run_follow_those_of_the_first(self):
        first = tiny_completed_run({1: tiny_client_result([0.0, 0.4]), 2: tiny_client_result([0.2, 0.6])})
        second = tiny_completed_run({1: tiny_client_result([0.4, 0.7], confusion_matrix=[[0, 1], [1, 0]]),
                                     2: tiny_client_result([0.6, 0.9], confusion_matrix=[[0, 1], [1, 0]])})
        result = self.combine(first, second)
        np.testing.assert_allclose(result['clients_accuracy'], [[0.0, 0.4, 0.7], [0.2, 0.6, 0.9]])
        np.testing.assert_allclose(result['accuracy'], [0.1, 0.5, 0.8])
        np.testing.assert_array_equal(result['confusion_matrix'], [[0, 1], [1, 0]])  # final model
        self.assertEqual(result['config']['number_rounds'], 2)

    def test_times_and_costs_are_those_of_both_runs(self):
        result = self.combine(self.run_lasting(2.2, size=100, memory=700.0),
                              self.run_lasting(1.1, size=50, memory=600.0))
        self.assertEqual(result['config']['timing'], {'total_s': 5.3, 'wait_clients_s': 0.2, 'federated_s': 3.3,
                                                      'rounds_s': [2.2, 1.1]})
        self.assertEqual(result['config']['clients']['1'],
                         {'training_time_s': 3.3, 'bytes_to_client': 150, 'peak_memory_mb': 700.0})
        np.testing.assert_array_equal(result['clients_costs']['training_time_s'], [[2.2, 1.1]])

    def test_costs_with_the_names_of_older_versions_are_joined(self):
        result = self.combine(self.run_lasting(2.0), self.run_lasting(3.0), old_names={
            'training_time_s': 'training_execution_time_s', 'bytes_to_client': 'bytes_sent'})
        client = result['config']['clients']['1']
        self.assertEqual((client['training_execution_time_s'], client['bytes_sent']), (5.0, 200))

    def test_costs_known_for_only_one_of_the_runs_are_left_out(self):
        without_costs = tiny_completed_run({1: tiny_client_result()})
        for runs in ((without_costs, self.run_lasting(3.0)), (self.run_lasting(3.0), without_costs)):
            with self.subTest(first_has_costs=runs[1] is without_costs):
                output = os.path.join(self.results_dir, f'combined_{len(os.listdir(self.results_dir))}')
                result = self.combine(*runs, output=output)
                self.assertEqual((result['config']['timing'], result['config']['clients']), ({}, {'1': {}}))
                self.assertIsNone(result['clients_costs']['training_time_s'])

    def test_runs_that_are_not_a_continuation_are_rejected(self):
        def run(*ids, **settings):
            run = tiny_completed_run({client_id: tiny_client_result() for client_id in ids})
            for client in run.clients.values():
                client.settings = settings
            return run

        centralized = run(1, 2)
        centralized.algorithm = {'name': CENTRALIZED, 'params': {}}
        self.assert_rejected(r"same clients: \['1', '2'\] and \['2', '3'\]", run(1, 2), run(2, 3))
        self.assert_rejected('same clients', run(1, 2), run(1))
        self.assert_rejected('centralized run cannot be resumed', centralized, centralized)
        self.assert_rejected('not evaluated on the same data', run(1, 2),
                             run(1, 2, evaluated_on='validation fold 0 of 4'))

    def test_an_existing_folder_is_not_overwritten(self):
        run = tiny_completed_run({1: tiny_client_result()})
        existing = save_run(run, self.results_dir)
        with open(os.path.join(existing, 'config.json')) as f:
            config = f.read()
        with self.assertRaisesRegex(FileExistsError, 'already exists'):
            combine_runs(save_run(run, self.results_dir), save_run(run, self.results_dir), existing)
        with open(os.path.join(existing, 'config.json')) as f:
            self.assertEqual(f.read(), config)

    def test_without_the_ids_only_the_number_of_clients_is_compared(self):
        paths = [save_run(tiny_completed_run({i: tiny_client_result() for i in ids}), self.results_dir)
                 for ids in ((1, 2), (3, 4), (1,))]
        for path in paths:  # results saved by older versions do not have the ids
            with open(os.path.join(path, 'config.json')) as f:
                config = json.load(f)
            del config['clients']
            with open(os.path.join(path, 'config.json'), 'w') as f:
                json.dump(config, f)
        with self.assertRaisesRegex(ValueError, 'same clients: 2 and 1'):
            combine_runs(paths[0], paths[2], self.output)
        self.assertEqual(load_result(combine_runs(paths[0], paths[1], self.output))['config']['number_rounds'], 2)


if __name__ == '__main__':
    unittest.main()
