import os
import random
import tempfile
import unittest

from foedus.results.store import list_results, save_run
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


if __name__ == '__main__':
    unittest.main()
