"""Evaluation plots: saved as PNG files, never shown in a window (it would block the end of the run)."""
import os
import tempfile
import unittest
from unittest import mock

from matplotlib import pyplot as plt

from foedus.results.plots import PlotGenerator
from tests.clients import tiny_client_result, tiny_completed_run


class TestPlotGenerator(unittest.TestCase):

    def test_every_plot_is_saved_without_opening_windows(self):
        profiling = {'training_n_instructions': 10, 'max_ram_used': 2048}
        run = tiny_completed_run({c: tiny_client_result(training_time_s=1.0 + c, profiling=profiling) for c in (1, 2)})
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(plt, 'show') as show:
            PlotGenerator(tmp).plot_all(run)
            saved = sorted(os.listdir(tmp))
        self.assertEqual(saved, sorted(f"{name}.png" for name in (
            'accuracy_per_client', 'loss_per_client', 'accuracy_average', 'loss_average', 'confusion_matrix',
            'profiling_training_n_instructions', 'profiling_training_execution_time', 'profiling_max_ram_used')))
        show.assert_not_called()


if __name__ == '__main__':
    unittest.main()
