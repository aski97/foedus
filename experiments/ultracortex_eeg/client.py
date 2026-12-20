import argparse
from dataclasses import replace

from foedus import FederatedClient, RunConfig, configure_logging
from config import CONFIGS
from data import load_subject


def make_client(client_id: int, config: RunConfig) -> FederatedClient:
    return config.create_client(client_id, load_subject(client_id))


# Program of a single client, connected to server.py over TCP. A simulation (server.py --inprocess) does not run it: it
# only uses make_client.
if __name__ == "__main__":
    from foedus.transport import TcpClientTransport

    # get arguments from the console
    parser = argparse.ArgumentParser()
    parser.add_argument('id', type=int, help='Client ID')
    parser.add_argument('--config', default='FedAvg', choices=CONFIGS, help='The same configuration as the server')
    parser.add_argument('--validation-fold', type=int, help='The same as the server')
    args = parser.parse_args()
    configure_logging()

    server_address = ('localhost', 12345)

    config = CONFIGS[args.config]
    if args.validation_fold is not None:
        config = replace(config, validation_fold=args.validation_fold)
    TcpClientTransport(server_address).run(make_client(args.id, config))
