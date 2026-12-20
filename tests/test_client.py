"""
Client-side behaviour required by the aggregation algorithms (no network: internal methods are called directly).
"""
import os
import random
import threading
import time
import unittest

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
import tensorflow as tf
from tensorflow import keras

from foedus import FederatedClient, FinalModel, GlobalModel, TrainingConfig
from foedus.aggregation import FedAvg, FedRep, FedSGD
from foedus.client import client_seed
from tests.clients import (prepared_client, slow_evaluations, tiny_client, tiny_config, tiny_data, tiny_model,
                           tiny_model_without_batchnorm)


class TestClientConstruction(unittest.TestCase):

    def test_client_with_only_the_required_settings_completes_a_run(self):
        config = TrainingConfig(tiny_model, keras.optimizers.Adam(0.01), keras.losses.CategoricalCrossentropy())
        client = FederatedClient(config, client_id=0, data=tiny_data())
        initial = tiny_model().get_weights()
        update = client.fit(GlobalModel(initial, FedAvg().client_instructions()))
        report = client.finish(FinalModel(update.weights))
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(update.weights, initial)))  # it trained
        self.assertEqual((update.settings['local_epochs'], update.settings['training']['batch_size']), (1, 32))
        # 3 classes, taken from the labels; the 10 test samples are classified in both evaluations
        self.assertEqual(report.global_confusion_matrices.shape, (2, 3, 3))
        accuracy = report.global_evaluations[:, 0]
        np.testing.assert_allclose(accuracy * 10, np.round(accuracy * 10), atol=1e-5)

    def test_clients_sharing_a_config_have_independent_optimizers(self):
        config = tiny_config()
        a, b = (FederatedClient(config, client_id=i, data=tiny_data(i)) for i in range(2))
        b.prepare()
        a.fit(GlobalModel(tiny_model().get_weights(), FedAvg().client_instructions()))
        self.assertGreater(int(a._model.optimizer.iterations.numpy()), 0)
        self.assertEqual(int(b._model.optimizer.iterations.numpy()), 0)

    def test_invalid_data_is_rejected(self):
        x_train, x_test, y_train, y_test = tiny_data()
        with self.assertRaisesRegex(ValueError, 'one-hot'):
            tiny_client(data=(x_train, x_test, y_train.argmax(axis=1), y_test.argmax(axis=1)))
        with self.assertRaisesRegex(ValueError, 'order of the data'):
            tiny_client(data=(x_train, y_train, x_test, y_test))


class TestClientCosts(unittest.TestCase):

    def test_training_time_does_not_include_the_evaluations(self):
        client = tiny_client()
        weights = tiny_model().get_weights()
        client.fit(GlobalModel(weights, FedAvg().client_instructions()))  # it also compiles the steps
        with slow_evaluations(0.5):
            update = client.fit(GlobalModel(weights))
        self.assertGreaterEqual(update.evaluation_time_s, 1.0)  # received model and trained model
        self.assertGreater(update.training_time_s, 0)
        self.assertLess(update.training_time_s, 0.5)


class TestClientLocalUpdate(unittest.TestCase):

    def test_fedsgd_sends_full_gradient_at_received_model(self):
        c = prepared_client(FedSGD().client_instructions(), model=tiny_model_without_batchnorm)
        w_t = c._model.get_weights()
        c._update_weights(w_t)
        # McMahan et al.: g_k = grad F_k(w_t), full-batch gradient on all local data
        with tf.GradientTape() as tape:
            loss = c._config.loss(c.y_train, c._model(c.x_train, training=True))
        expected = tape.gradient(loss, c._model.trainable_variables)
        c._train_model()
        for got, exp in zip(c.gradients, expected):
            np.testing.assert_allclose(got, exp.numpy(), rtol=1e-4, atol=1e-6)
        for got, exp in zip(c._model.get_weights(), w_t):  # no local training
            np.testing.assert_array_equal(got, exp)

    def test_fedsgd_gradients_aligned_with_model_weights(self):
        c = prepared_client(FedSGD().client_instructions())  # with BatchNormalization (non-trainable statistics)
        c._update_weights(c._model.get_weights())
        c._train_model()
        self.assertEqual(len(c.gradients), len(c._model.weights))
        for grad, variable in zip(c.gradients, c._model.weights):
            if variable.trainable:
                self.assertEqual(grad.shape, tuple(variable.shape))
            else:
                self.assertIsNone(grad)

    def test_fedrep_keeps_personal_head_and_sends_only_base(self):
        c = prepared_client(FedRep(n_head_arrays=2, head_epochs=2, base_epochs=1).client_instructions())
        server_model = c._model.get_weights()
        c._update_weights(server_model)
        c._train_model()
        split = len(server_model) - 2
        self.assertEqual(len(c.weights), split)  # only the base leaves the client
        trained_head = [w.copy() for w in c._personal_head]
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(trained_head, server_model[split:])))
        # next round: the server sends a new base and its (initial) head -> the client keeps its own head
        new_base = [w + 1.0 for w in server_model[:split]]
        c._update_weights(new_base + server_model[split:])
        loaded = c._model.get_weights()
        for a, b in zip(loaded[:split], new_base):
            np.testing.assert_allclose(a, b)
        for a, b in zip(loaded[split:], trained_head):
            np.testing.assert_array_equal(a, b)

    def test_train_part_leaves_frozen_weights_unchanged(self):
        c = prepared_client()
        split = len(c._model.weights) - 2
        frozen, trained = c._model.weights[:split], c._model.weights[split:]
        before = [v.numpy().copy() for v in frozen]
        c._train_part(trained, frozen, epochs=3, phase='head')
        for v, b in zip(frozen, before):  # trainable weights AND BatchNorm moving statistics
            np.testing.assert_array_equal(v.numpy(), b)

    def test_training_applies_model_regularization(self):
        # same initialization and data: a strong L2 penalty must end with a smaller kernel
        def kernel_norm_after_training(l2):
            def model():
                reg = keras.regularizers.L2(l2) if l2 else None
                return keras.Sequential([keras.Input((4,)), keras.layers.Dense(3, activation='softmax',
                                                                               kernel_regularizer=reg)])
            c = prepared_client(model=model)
            c._train_model()
            return float(np.linalg.norm(c._model.get_weights()[0]))
        self.assertLess(kernel_norm_after_training(1.0), kernel_norm_after_training(0.0))

    def test_evaluation_loss_is_mean_over_samples(self):
        # 10 test samples with batch size 8: batches of 8 and 2 must weigh by their size
        c = prepared_client(model=tiny_model_without_batchnorm)
        expected = float(c._config.loss(c.y_test, c._model(c.x_test, training=False)))
        accuracy, loss = c._evaluate_global_model()
        self.assertAlmostEqual(loss, expected, places=5)

    def test_optimizer_state_reset_restores_the_freshly_created_optimizer(self):
        # every variable returns to its initial value, which is not always zero (Adagrad accumulators start at
        # 0.1) and includes the learning rate
        c = prepared_client(model=tiny_model_without_batchnorm, optimizer=keras.optimizers.Adagrad(0.1))
        opt = c._model.optimizer
        initial = [v.numpy().copy() for v in opt.variables]
        c._train_model()
        self.assertFalse(all(np.array_equal(v.numpy(), value) for v, value in zip(opt.variables, initial)))
        c._reset_optimizer_state()
        for v, value in zip(opt.variables, initial):
            np.testing.assert_array_equal(v.numpy(), value, err_msg=v.path)

    def test_fedsgd_gradient_of_embedding_model(self):
        # tape.gradient returns tf.IndexedSlices for an Embedding table: it must be sent as a dense array
        def model():
            return keras.Sequential([keras.Input((5,), dtype='int32'), keras.layers.Embedding(20, 3),
                                     keras.layers.Flatten(), keras.layers.Dense(3, activation='softmax')])

        rng = np.random.default_rng(0)
        x = rng.integers(0, 20, size=(40, 5))
        y = keras.utils.to_categorical(rng.integers(0, 3, size=40), 3)
        c = prepared_client(FedSGD().client_instructions(), model=model, data=(x[:30], x[30:], y[:30], y[30:]))
        with tf.GradientTape() as tape:
            loss = c._config.loss(c.y_train, c._model(c.x_train, training=True))
        expected = [tf.convert_to_tensor(g).numpy() for g in tape.gradient(loss, c._model.trainable_variables)]
        c._train_model()
        for got, exp in zip(c.gradients, expected):
            np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-6)

    def test_fedrep_base_phase_starts_from_a_fresh_optimizer(self):
        # Collins et al. 2021, Algorithm 1: head and base are two separate optimizations; the base phase must not
        # inherit the step counter of the head phase (Adam bias correction, learning-rate schedule)
        c = prepared_client(FedRep(n_head_arrays=2, head_epochs=3, base_epochs=1).client_instructions())
        c._update_weights(c._model.get_weights())
        c._train_model()
        steps_per_epoch = -(-len(c.x_train) // c._config.batch_size)
        self.assertEqual(int(c._model.optimizer.iterations.numpy()), 1 * steps_per_epoch)  # base steps only


class TestSeed(unittest.TestCase):

    def order_of_the_samples(self, client_id):
        """Order in which a client with the seed of the run sees its samples in the first epoch."""
        x = np.arange(30 * 4, dtype='float32').reshape(30, 4)
        _, x_test, y_train, y_test = tiny_data()
        client = tiny_client(client_id, data=(x, x_test, y_train, y_test))
        client.set_seed(1)
        client.prepare()
        client._run_epochs(client._model.trainable_variables, 1, 'model')
        return client.x_train[:, 0].tolist()

    def test_seed_of_a_client_is_the_same_in_every_process(self):
        # over TCP every client is another process: a fixed value also detects a seed that changes at every start
        self.assertEqual(client_seed(1, 'a'), 121187926)

    def test_a_client_prepared_meanwhile_does_not_change_the_training(self):
        # the dropout seeds are drawn when the model is built: the slow client pauses before the dropout layer, while
        # another client is prepared in this thread
        def model_with_dropout(pause=0.0):
            def build():
                hidden = keras.layers.Dense(8, activation='relu')
                time.sleep(pause)
                return keras.Sequential([keras.Input((4,)), hidden, keras.layers.Dropout(0.5),
                                         keras.layers.Dense(3, activation='softmax')])
            return build

        initial = model_with_dropout()().get_weights()

        def trained_weights(client):
            return client.fit(GlobalModel(initial, FedAvg().client_instructions())).weights

        alone = tiny_client(0, model=model_with_dropout())
        slow = tiny_client(0, model=model_with_dropout(pause=0.5))
        other = tiny_client(1)
        for client in (alone, slow, other):
            client.set_seed(1)
        thread = threading.Thread(target=slow.prepare)
        thread.start()
        time.sleep(0.1)
        other.prepare()
        thread.join()
        for expected, got in zip(trained_weights(alone), trained_weights(slow)):
            np.testing.assert_array_equal(expected, got)

    def test_the_random_state_of_the_application_is_not_changed(self):
        random.seed(5)
        np.random.seed(5)
        expected = (random.random(), np.random.random())
        random.seed(5)
        np.random.seed(5)
        prepared_client()
        self.assertEqual((random.random(), np.random.random()), expected)

    def test_clients_with_the_same_seed_shuffle_their_data_in_different_orders(self):
        self.assertNotEqual(self.order_of_the_samples(0), self.order_of_the_samples(1))
        self.assertNotEqual(self.order_of_the_samples('a'), self.order_of_the_samples('b'))
        self.assertEqual(self.order_of_the_samples(1), self.order_of_the_samples(1))


if __name__ == '__main__':
    unittest.main()
