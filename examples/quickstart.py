"""Five clients learn to recognize handwritten digits (scikit-learn's small dataset) without sharing their images."""
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from tensorflow import keras

from foedus import FederatedClient, FederatedServer, TrainingConfig, configure_logging
from foedus.aggregation import FedAvg
from foedus.transport import InProcessTransport

N_CLIENTS = 5


def build_model():
    return keras.Sequential([
        keras.Input((64,)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ])


def load_data(client_id):
    """Each client has a different part of the images."""
    x, y = load_digits(return_X_y=True)
    x, y = x[client_id::N_CLIENTS] / 16, keras.utils.to_categorical(y[client_id::N_CLIENTS])
    return train_test_split(x, y, test_size=0.25, random_state=0)


config = TrainingConfig(
    model=build_model,
    optimizer=keras.optimizers.SGD(0.1),
    loss=keras.losses.CategoricalCrossentropy(),
)

if __name__ == "__main__":
    configure_logging()  # show the progress of the run
    clients = [FederatedClient(config, client_id=i, data=load_data(i)) for i in range(N_CLIENTS)]

    server = FederatedServer(build_model, number_clients=N_CLIENTS, number_rounds=20)
    server.set_aggregation_algorithm(FedAvg())
    server.run(InProcessTransport(clients))
