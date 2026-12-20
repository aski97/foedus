import argparse
from dataclasses import replace

from foedus import FederatedClient, RunConfig, configure_logging
from config import CONFIGS
from data import describe_source, load_client_data


def make_client(client_id: int, config: RunConfig) -> FederatedClient:
    """Client with the digits of one writer (Federated EMNIST) or with one part of MNIST for each client."""
    return config.create_client(client_id, load_client_data(client_id, config.number_clients),
                                info={'data_source': describe_source()})


# Program of a single client, connected to server.py over TCP. A simulation (server.py --inprocess) does not run it: it
# only uses make_client.
if __name__ == "__main__":
    from foedus.transport import TcpClientTransport

    # get arguments from the console
    parser = argparse.ArgumentParser()
    parser.add_argument('id', type=int, help='Client ID')
    parser.add_argument('--config', default='FedAvg', choices=CONFIGS, help='The same configuration as the server')
    parser.add_argument('--clients', type=int,
                        help='Number of clients of the server (used only to split MNIST, without Federated EMNIST)')
    parser.add_argument('--local-epochs', type=int, help='Epochs per round (default: from the configuration)')
    parser.add_argument('--validation-fold', type=int, help='The same as the server')
    args = parser.parse_args()
    configure_logging()

    server_address = ('localhost', 12345)

    config = CONFIGS[args.config]
    config = replace(config, number_clients=args.clients or config.number_clients,
                     local_epochs=args.local_epochs or config.local_epochs)
    if args.validation_fold is not None:
        config = replace(config, validation_fold=args.validation_fold)
    TcpClientTransport(server_address).run(make_client(args.id, config))
