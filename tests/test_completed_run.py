import unittest

import numpy as np

from tests.clients import tiny_client_result, tiny_completed_run


class TestCompletedRun(unittest.TestCase):

    def test_clients_are_in_id_order_whatever_the_order_they_finished_in(self):
        run = tiny_completed_run({10: tiny_client_result([0.0, 0.3, 1.0]), 2: tiny_client_result([0.2, 0.5, 0.6])})
        self.assertEqual(list(run.clients), [2, 10])
        np.testing.assert_array_equal(run.clients_accuracy, [[0.2, 0.5, 0.6], [0.0, 0.3, 1.0]])
        np.testing.assert_allclose(run.accuracy, [0.1, 0.4, 0.8])
        np.testing.assert_allclose(run.loss, [0.9, 0.6, 0.2])
        self.assertEqual((run.number_clients, run.number_rounds), (2, 2))  # the initial model is not a round

    def test_confusion_matrix_ignores_the_clients_without_samples_of_a_class(self):
        run = tiny_completed_run({1: tiny_client_result(confusion_matrix=[[0.5, 0.5], [0, 0]]),
                                  2: tiny_client_result(confusion_matrix=[[1, 0], [0.2, 0.8]])})
        np.testing.assert_allclose(run.confusion_matrix, [[0.75, 0.25], [0.2, 0.8]])

    def test_class_without_samples_in_any_client_has_an_empty_row(self):
        run = tiny_completed_run({1: tiny_client_result(confusion_matrix=[[1, 0], [0, 0]])})
        np.testing.assert_array_equal(run.confusion_matrix, [[1, 0], [0, 0]])


if __name__ == '__main__':
    unittest.main()
