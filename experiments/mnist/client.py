import argparse

from foedus import FederatedClient
from foedus.transport import TcpClientTransport
from data import describe_source, load_client_data
from model import TRAINING_CONFIG


def make_client(client_id: int, epochs: int = 40, num_clients: int = 10) -> FederatedClient:
    """Client with the digits of one writer (Federated EMNIST) or with one of `num_clients` parts of MNIST."""
    return FederatedClient(TRAINING_CONFIG, client_id, load_client_data(client_id, num_clients), epochs,
                           info={'data_source': describe_source()})


if __name__ == "__main__":
    # get arguments from the console
    parser = argparse.ArgumentParser()
    parser.add_argument('id', type=int, help='Client ID')
    parser.add_argument('--num-clients', type=int, default=10,
                        help='Total number of clients (used only by the keras MNIST fallback split)')
    parser.add_argument('--epochs', type=int, default=40, help='Local training epochs per round')
    args = parser.parse_args()

    server_address = ('localhost', 12345)

    client = make_client(args.id, args.epochs, args.num_clients)
    client.enable_op_determinism()
    TcpClientTransport(server_address).run(client)
