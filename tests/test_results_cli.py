import contextlib
import io
import unittest

from foedus.results.cli import compare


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


if __name__ == '__main__':
    unittest.main()
