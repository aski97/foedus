"""Costs of a federation: measures that a client cannot take must not stop it."""
import sys
import unittest
from unittest import mock

import numpy as np

from foedus import ClientUpdate
from foedus.costs import peak_memory_mb, total_cost, valid_measure
from foedus.messages import arrays_bytes


class TestCosts(unittest.TestCase):

    def test_memory_is_unknown_where_the_system_does_not_measure_it(self):
        with mock.patch.dict(sys.modules, {'resource': None}):  # as on Windows: the import fails
            self.assertIsNone(peak_memory_mb())

    def test_only_finite_and_not_negative_numbers_are_valid_measures(self):
        self.assertEqual([valid_measure(value) for value in (0, 1.5, np.float32(2))], [0, 1.5, 2])
        for value in (None, 'abc', [1, 2], -1, float('nan'), float('inf'), 10 ** 400):
            with self.subTest(value=str(value)[:10]):
                self.assertIsNone(valid_measure(value))

    def test_total_ignores_the_rounds_without_a_measure(self):
        self.assertEqual(total_cost(np.array([1.0, np.nan, 2.0])), 3.0)
        self.assertIsNone(total_cost(np.array([np.nan, np.nan])))

    def test_size_of_a_message_counts_weights_and_gradients(self):
        weights = [np.zeros((2, 3), 'float32'), np.zeros(4, 'float32')]
        update = ClientUpdate(1, weights, [np.zeros((2, 3), 'float32'), None], 10, evaluation=(0.5, 1.0))
        self.assertEqual(arrays_bytes(update), 4 * (6 + 4 + 6))


if __name__ == '__main__':
    unittest.main()
