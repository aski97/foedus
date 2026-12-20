"""
Server logic without any network: the clients are fake proxies that record the requests and answer with
predictable updates, so the federated protocol can be checked exactly.
"""
import json
import os
import tempfile
import threading
import time
import unittest

import numpy as np

from foedus import ClientReport, ClientUpdate, FederatedServer, FinalModel, GlobalModel
from foedus.aggregation import AggregationAlgorithm, FedAvg, FedAvgMomentum
from foedus.compatibility import describe_model
from foedus.results.store import load_result
from foedus.transport import ClientProxy, ClientUnavailable, ServerTransport
from tests.clients import tiny_config, tiny_model, tiny_server


class ScriptedClient(ClientProxy):
    """Answers every global model with the model shifted by `delta`; records the requests it receives."""

    def __init__(self, client_id, n_samples=10, delta=0.0, fail_at_round=None, training=None, times=(0.5, 0.25),
                 peak_memory_mb=None):
        self.client_id, self.n_samples, self.delta, self.fail_at_round = client_id, n_samples, delta, fail_at_round
        self.training = training or {}  # TrainingConfig.settings()
        self.times = times  # training and evaluation, in seconds
        self.peak_memory_mb = peak_memory_mb
        self.requests = []
        self.bytes_to_client, self.bytes_from_client = 0, None  # this transport does not count what it receives

    def fit(self, request):
        self.requests.append(request)
        self.bytes_to_client += 100 * int(self.client_id)
        if self.fail_at_round == len(self.requests):
            raise ClientUnavailable(f"client {self.client_id} disconnected")
        return ClientUpdate(self.client_id, [w + self.delta for w in request.weights], None, self.n_samples,
                            evaluation=(0.5, 1.0), settings={'local_epochs': 1, 'training': self.training},
                            training_time_s=self.times[0], evaluation_time_s=self.times[1])

    def finish(self, request):
        self.requests.append(request)
        self.bytes_to_client += 1
        rounds = len(self.requests) - 1
        accuracy = np.linspace(0.1, 0.9, rounds + 1) + self.client_id / 100  # distinct per client and round
        confusion_matrices = np.zeros((rounds + 1, 3, 3))
        confusion_matrices[:-1, :, 0] = 1  # every model but the final one always predicts the first class
        confusion_matrices[-1] = np.eye(3)
        return ClientReport(client_id=self.client_id,
                            global_evaluations=np.stack([accuracy, 1 - accuracy], axis=1),
                            local_evaluations=np.zeros((rounds, 2)),
                            global_confusion_matrices=confusion_matrices,
                            local_confusion_matrices=np.tile(np.eye(3), (rounds, 1, 1)),
                            peak_memory_mb=self.peak_memory_mb)


class ScriptedTransport(ServerTransport):
    name = 'scripted'

    def __init__(self, clients):
        self.clients, self.closed = clients, False

    def connect(self, number_clients):
        assert number_clients == len(self.clients)
        return self.clients

    def call_all(self, clients, call):
        return [call(client) for client in clients]

    def close(self):
        self.closed = True


class RecordingAlgorithm(AggregationAlgorithm):
    """FedAvg that records the order in which it receives the clients."""

    def __init__(self):
        self.orders = []

    def aggregate_weights(self, updates, global_weights):
        self.orders.append([update.client_id for update in updates])
        return FedAvg().aggregate_weights(updates, global_weights)


class TestFederatedServer(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make_server(self, n_clients, rounds, algorithm=None):
        server = tiny_server(n_clients, rounds)
        server.set_seed(seed=0)
        server.enable_evaluations_plots(False)
        server.set_results_dir(self.tmp.name)
        if algorithm is not None:
            server.set_aggregation_algorithm(algorithm)
        return server

    def test_protocol_rounds_configuration_and_final_model(self):
        rounds = 3
        clients = [ScriptedClient(1, n_samples=10, delta=1.0), ScriptedClient(2, n_samples=30, delta=-1.0)]
        server = self.make_server(2, rounds)
        initial = server._initialize_global_model()
        server.run(ScriptedTransport(clients))

        step = (10 * 1.0 + 30 * -1.0) / 40  # FedAvg: mean of the client updates weighted by their samples
        for client in clients:
            self.assertEqual([type(r) for r in client.requests], [GlobalModel] * rounds + [FinalModel])
            # the instructions and the description of the model travel only with the first model
            self.assertEqual(client.requests[0].instructions, FedAvg().client_instructions())
            self.assertEqual(client.requests[0].architecture, describe_model(tiny_model()))
            self.assertTrue(all(r.instructions is None and r.architecture is None for r in client.requests[1:rounds]))
            # round r starts from the model aggregated after r rounds
            for r, request in enumerate(client.requests):
                for got, start in zip(request.weights, initial):
                    np.testing.assert_allclose(got, start + r * step, rtol=1e-6)
        for got, final in zip(clients[0].requests[-1].weights, server.weights):
            np.testing.assert_array_equal(got, final)

    def test_aggregation_receives_clients_in_id_order(self):
        # the connection order (here 3, 1, 2) must not change the aggregation: float sums depend on the order
        algorithm = RecordingAlgorithm()
        server = self.make_server(3, 2, algorithm)
        server.run(ScriptedTransport([ScriptedClient(3), ScriptedClient(1), ScriptedClient(2)]))
        self.assertEqual(algorithm.orders, [[1, 2, 3], [1, 2, 3]])

    def test_clients_with_the_same_id_are_an_error(self):
        for ids in ([1, 2, 1], [1, "1", 1]):  # 1 and "1" are different ids with the same position in the order
            with self.subTest(ids=ids):
                transport = ScriptedTransport([ScriptedClient(client_id) for client_id in ids])
                with self.assertRaisesRegex(ValueError, "same id: 1$"):
                    self.make_server(3, 1).run(transport)
                self.assertTrue(transport.closed)

    def test_run_folder_contains_reports_transport_and_costs(self):
        rounds = 2
        server = self.make_server(2, rounds)
        server.set_run_metadata(dataset='tiny')
        # wrong measures of a client are ignored: they do not stop the run
        clients = [ScriptedClient(2), ScriptedClient(1, times=('abc', float('inf')), peak_memory_mb='a lot')]
        path = server.run(ScriptedTransport(clients))

        config = json.load(open(os.path.join(path, 'config.json')))
        self.assertEqual(config['transport'], 'scripted')
        self.assertEqual(config['clients']['1']['bytes_to_client'], 201)  # whole run, final model included
        self.assertEqual(config['clients']['2']['local_epochs'], 1)
        self.assertEqual(config['clients']['2']['training_time_s'], 1.0)  # total of the rounds
        self.assertEqual(config['clients']['2']['evaluation_time_s'], 0.5)
        for not_measured in ('training_time_s', 'evaluation_time_s', 'bytes_from_client', 'peak_memory_mb'):
            self.assertNotIn(not_measured, config['clients']['1'])
        costs = load_result(path)['clients_costs']  # rows in client id order, one column per round
        np.testing.assert_array_equal(costs['training_time_s'], [[np.nan, np.nan], [0.5, 0.5]])
        np.testing.assert_array_equal(costs['bytes_to_client'], [[100, 100], [200, 200]])
        self.assertIsNone(costs['bytes_from_client'])
        self.assertNotIn('costs', config)  # they are of the clients, not of the whole run
        self.assertEqual(config['metadata'], {'dataset': 'tiny'})
        self.assertEqual(len(config['timing']['rounds_s']), rounds)
        accuracies = np.load(os.path.join(path, 'clients', 'accuracy.npy'))
        expected = np.linspace(0.1, 0.9, rounds + 1)
        np.testing.assert_allclose(accuracies, [expected + 0.01, expected + 0.02])  # rows in client id order
        np.testing.assert_array_equal(np.load(os.path.join(path, 'confusion_matrix.npy')), np.eye(3))  # final model

    def test_clients_with_different_training_settings_are_reported_after_the_first_round(self):
        clients = [ScriptedClient(1, training=tiny_config().settings()),
                   ScriptedClient(2, training=tiny_config(batch_size=4).settings())]
        server = self.make_server(2, 2)
        with self.assertLogs('foedus.server', 'WARNING') as logs:
            server.run(ScriptedTransport(clients))
        self.assertEqual(len(logs.output), 1)
        self.assertIn('batch_size: 8 (client 1), 4 (client 2)', logs.output[0])

    def test_clients_with_the_same_settings_give_no_warning(self):
        server = self.make_server(2, 1)
        with self.assertNoLogs('foedus.server', 'WARNING'):
            server.run(ScriptedTransport([ScriptedClient(i, training=tiny_config().settings()) for i in (1, 2)]))

    def test_wrong_number_of_class_names_is_an_error_before_the_training(self):
        server = FederatedServer(tiny_model, 1, 1, class_names=['a', 'b'])
        client = ScriptedClient(1)
        with self.assertRaisesRegex(ValueError, "2 names, but the model has 3 classes"):
            server.run(ScriptedTransport([client]))
        self.assertEqual(client.requests, [])

    def test_run_without_rounds_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "number_rounds must be at least 1: got 0"):
            FederatedServer(tiny_model, 1, 0)

    def test_class_names_default_to_numbers(self):
        server = FederatedServer(tiny_model, 1, 1)
        server.set_results_dir(self.tmp.name)
        path = server.run(ScriptedTransport([ScriptedClient(1)]))  # the plots need the names
        self.assertTrue(os.listdir(os.path.join(path, 'plots')))

    def test_unavailable_client_stops_the_run_and_closes_the_transport(self):
        transport = ScriptedTransport([ScriptedClient(1), ScriptedClient(2, fail_at_round=2)])
        server = self.make_server(2, 3)
        with self.assertRaises(ClientUnavailable):
            server.run(transport)
        self.assertTrue(transport.closed)
        self.assertIsNone(server.last_run_path)  # no partial results saved as a run

    def test_server_optimizer_step_skips_batchnorm_statistics(self):
        # tiny_model has BatchNormalization: its moving statistics take the average of the clients,
        # the trainable arrays the momentum step
        rounds = 3
        clients = [ScriptedClient(1, delta=1.0), ScriptedClient(2, delta=1.0)]
        server = self.make_server(2, rounds, FedAvgMomentum(beta=0.9))
        initial = server._initialize_global_model()
        server.run(ScriptedTransport(clients))
        final = clients[0].requests[-1].weights
        momentum_shift = sum(0.9 ** k * (rounds - k) for k in range(rounds))  # sum of m_t with Delta_t = 1
        trainable = [v.trainable for v in tiny_model().weights]
        self.assertIn(False, trainable)
        for w0, w, is_trainable in zip(initial, final, trainable):
            np.testing.assert_allclose(w, w0 + (momentum_shift if is_trainable else rounds), rtol=1e-6)


class ConcurrentTransport(ScriptedTransport):
    """Keeps the default call_all of ServerTransport (concurrent), as the real transports do."""
    call_all = ServerTransport.call_all


class TestDefaultCallAll(unittest.TestCase):
    """ServerTransport.call_all, used by the real transports (concurrent calls)."""

    def test_first_failure_is_raised_without_waiting_for_the_other_clients(self):
        release, slow_started = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def call(client):
            if client == 'lost':
                slow_started.wait(timeout=5)  # as with real clients, the other call is already running
                raise ClientUnavailable("lost")
            slow_started.set()
            release.wait(timeout=20)  # a client still training (or hung)
            return client

        start = time.time()
        with self.assertRaises(ClientUnavailable):
            ConcurrentTransport([]).call_all(['lost', 'slow'], call)
        self.assertLess(time.time() - start, 5)


if __name__ == '__main__':
    unittest.main()
