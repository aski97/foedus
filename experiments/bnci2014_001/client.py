import argparse
from dataclasses import replace

from tensorflow import keras

from foedus import FederatedClient, RunConfig, configure_logging
from config import CONFIGS
from data import load_subject

OPTIMIZERS = {'sgd': keras.optimizers.SGD, 'adam': keras.optimizers.Adam}


def make_client(subject: int, config: RunConfig) -> FederatedClient:
    return config.create_client(subject, load_subject(subject))


# Program of a single client, connected to server.py over TCP. A simulation (server.py --inprocess) does not run it: it
# only uses make_client.
if __name__ == "__main__":
    from foedus.transport import TcpClientTransport

    # get arguments from the console
    parser = argparse.ArgumentParser()
    parser.add_argument('id', type=int, help='Client ID')
    parser.add_argument('--config', default='FedAvg', choices=CONFIGS, help='The same configuration as the server')
    parser.add_argument('--local-epochs', type=int, help='Epochs per round (default: from the configuration)')
    parser.add_argument('--optimizer', choices=OPTIMIZERS, help='Optimizer of this client only (needs --lr)')
    parser.add_argument('--lr', type=float, help='Learning rate of --optimizer')
    parser.add_argument('--validation-fold', type=int, help='The same as the server')
    args = parser.parse_args()
    configure_logging()
    if (args.optimizer is None) != (args.lr is None):
        parser.error('--optimizer and --lr must be used together')

    server_address = ('localhost', 12345)

    config = CONFIGS[args.config]
    config = replace(config, local_epochs=args.local_epochs or config.local_epochs)
    if args.optimizer is not None:
        config = replace(config, training=replace(config.training, optimizer=OPTIMIZERS[args.optimizer](args.lr)))
    if args.validation_fold is not None:
        config = replace(config, validation_fold=args.validation_fold)
    TcpClientTransport(server_address).run(make_client(args.id, config))
