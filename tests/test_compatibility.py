"""Checks between the parties of a federation: same model for everybody, different training settings made visible."""
import unittest

from tensorflow import keras

from foedus import GlobalModel
from foedus.aggregation import FedAvg
from foedus.compatibility import check_same_model, describe_model, different_settings
from tests.clients import tiny_client, tiny_config, tiny_model

layers = keras.layers


def branched_model(second_activation='tanh', swap=False):
    """Two parallel layers that are then subtracted: the order of the connections matters."""
    inputs = keras.Input((4,))
    a, b = layers.Dense(8, activation='relu')(inputs), layers.Dense(8, activation=second_activation)(inputs)
    return keras.Model(inputs, layers.Dense(3)(layers.Subtract()([b, a] if swap else [a, b])))


class SubclassedModel(keras.Model):
    def __init__(self, units):
        super().__init__()
        self.dense = layers.Dense(units)
        self.dense.build((None, 4))

    def call(self, x):
        return self.dense(x)


def with_softmax_layer():
    # Keras calls this layer 'softmax' or 'softmax_1': not to be confused with the activation of the same name
    return keras.Sequential([keras.Input((4,)), layers.Dense(3, activation='softmax'), layers.Softmax()])


class TestSameModel(unittest.TestCase):

    def test_models_built_in_the_same_way_are_equal(self):
        for build in (tiny_model, branched_model, with_softmax_layer, lambda: SubclassedModel(3),
                      lambda: keras.Sequential([keras.Input((4,)), tiny_model(), layers.Dense(2)])):
            check_same_model(describe_model(build()), describe_model(build()), client_id=0)

    def test_different_models_are_rejected(self):
        def tiny(units=8, activation='relu', extra=()):
            return keras.Sequential([keras.Input((4,)), layers.Dense(units, activation=activation),
                                     layers.BatchNormalization(), *extra, layers.Dense(3, activation='softmax')])
        cases = {
            'width': (tiny(), tiny(units=16)),
            'one more layer': (tiny(), tiny(extra=[layers.Dense(8)])),
            'activation, same weight shapes': (tiny(), tiny(activation='tanh')),
            'layer without weights': (tiny(extra=[layers.Dropout(0.1)]), tiny(extra=[layers.Dropout(0.5)])),
            'connections': (branched_model(), branched_model(swap=True)),
            'subclassed': (SubclassedModel(3), SubclassedModel(4)),
        }
        for name, (server, client) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                check_same_model(describe_model(client), describe_model(server), client_id=0)

    def test_client_stops_before_training_and_says_what_is_different(self):
        def other_activation():
            return keras.Sequential([keras.Input((4,)), layers.Dense(8, activation='tanh'),
                                     layers.BatchNormalization(), layers.Dense(3, activation='softmax')])
        client = tiny_client(client_id=2, model=other_activation)
        server_model = tiny_model()
        with self.assertRaisesRegex(ValueError, r"client 2 .*\n.*activation: tanh, the server has relu"):
            client.fit(GlobalModel(server_model.get_weights(), FedAvg().client_instructions(),
                                   describe_model(server_model)))
        self.assertIsNone(client.weights)  # it did not even load the weights of the server


class TestDifferentSettings(unittest.TestCase):

    def differences(self, **changes):
        return different_settings({0: tiny_config().settings(), 10: tiny_config(**changes).settings(),
                                   2: tiny_config().settings()})

    def test_equal_settings_have_no_differences(self):
        self.assertEqual(self.differences(), [])

    def test_value_of_every_client_is_reported(self):
        self.assertEqual(self.differences(batch_size=4), ['batch_size: 8 (client 0, 2), 4 (client 10)'])
        self.assertEqual(self.differences(loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1)),
                         ['loss label_smoothing: 0.0 (client 0, 2), 0.1 (client 10)'])

    def test_settings_of_the_server_are_compared_with_the_clients(self):
        clients = {0: tiny_config().settings(), 1: tiny_config(batch_size=4).settings()}
        self.assertEqual(different_settings(clients, tiny_config().settings()),
                         ['batch_size: 8 (client 0 and the server), 4 (client 1)'])

    def test_different_optimizers_are_reported_without_their_parameters(self):
        self.assertEqual(self.differences(optimizer=keras.optimizers.SGD(0.1)),
                         ['optimizer: Adam (client 0, 2), SGD (client 10)'])


if __name__ == '__main__':
    unittest.main()
