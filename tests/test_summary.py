"""Summary of a run written in the log at its end."""
import logging
import unittest

import numpy as np

from foedus.results.completed_run import CompletedRun
from foedus.results.summary import RunSummary
from tests.clients import tiny_client_result, tiny_completed_run

TIMES = {'training_time_s': np.array([2.0, 1.0]), 'evaluation_time_s': np.array([0.5, 0.25])}


class TestCostsSummary(unittest.TestCase):

    def logged_costs(self, run: CompletedRun) -> str:
        logger = logging.getLogger('test_summary')
        with self.assertLogs(logger, 'INFO') as logs:
            RunSummary(logger).log_costs(run)
        return '\n'.join(logs.output)

    def test_costs_of_every_client(self):
        unknown = {name: np.full(2, np.nan) for name in TIMES}
        text = self.logged_costs(tiny_completed_run({
            1: tiny_client_result(costs=TIMES, bytes_to_client=3_000_000, bytes_from_client=1_500_000,
                                  peak_memory_mb=700.0),
            2: tiny_client_result(costs=unknown)}))
        self.assertIn('Client 1: training 3.00 s, evaluation 0.75 s, peak memory 700.00 MB, '
                      'sent to it 3.00 MB, received from it 1.50 MB', text)
        self.assertIn('Client 2: training n/a, evaluation n/a, peak memory n/a, '
                      'sent to it n/a, received from it n/a', text)

    def test_costs_of_a_centralized_run(self):
        run = tiny_completed_run({i: tiny_client_result(training_data_bytes=2_000_000) for i in (1, 2)})
        run.costs = TIMES
        text = self.logged_costs(run)
        self.assertIn('training 3.00 s, evaluation 0.75 s', text)
        self.assertIn('training data collected from the clients 4.00 MB', text)


if __name__ == '__main__':
    unittest.main()
