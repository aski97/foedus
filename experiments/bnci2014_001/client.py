import argparse
from dataclasses import replace

from tensorflow import keras

from foedus import FederatedClient, TrainingConfig
from foedus.transport import TcpClientTransport
from data import load_subject
from model import TRAINING_CONFIG

LOCAL_EPOCHS = 5
OPTIMIZERS = {'sgd': keras.optimizers.SGD, 'adam': keras.optimizers.Adam}


def make_client(subject: int, epochs: int = LOCAL_EPOCHS, config: TrainingConfig = TRAINING_CONFIG) -> FederatedClient:
    return FederatedClient(config, subject, load_subject(subject), epochs)


if __name__ == "__main__":
    # get arguments from the console
    parser = argparse.ArgumentParser()
    parser.add_argument('id', type=int, help='Client ID')
    parser.add_argument('--epochs', type=int, default=LOCAL_EPOCHS, help='Local epochs per round')
    parser.add_argument('--optimizer', choices=OPTIMIZERS, help='Optimizer of this client only (needs --lr)')
    parser.add_argument('--lr', type=float, help='Learning rate of --optimizer')
    args = parser.parse_args()
    if (args.optimizer is None) != (args.lr is None):
        parser.error('--optimizer and --lr must be used together')
    config = TRAINING_CONFIG
    if args.optimizer is not None:
        config = replace(config, optimizer=OPTIMIZERS[args.optimizer](args.lr))

    server_address = ('localhost', 12345)

    client = make_client(args.id, args.epochs, config)
    client.enable_op_determinism()
    TcpClientTransport(server_address).run(client)
