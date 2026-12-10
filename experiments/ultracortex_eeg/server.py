import argparse

from foedus import FederatedServer
from foedus.aggregation import FedAvg
from foedus.transport import InProcessTransport, TcpServerTransport
from model import CLASSES, build_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--inprocess', action='store_true',
                        help='Run the 6 clients in this process instead of waiting for them on TCP')
    args = parser.parse_args()

    server_address = ('localhost', 12345)

    # Server creation and execution
    server = FederatedServer(build_model, number_clients=6, number_rounds=8, class_names=CLASSES)
    server.set_aggregation_algorithm(FedAvg())
    server.enable_op_determinism()
    server.enable_clients_profiling(False)
    server.enable_evaluations_plots(True)
    if args.inprocess:
        from client import make_client
        clients = [make_client(i) for i in range(server.number_clients)]
        for client in clients:
            client.enable_op_determinism()
        server.run(InProcessTransport(clients))
    else:
        server.run(TcpServerTransport(server_address))
