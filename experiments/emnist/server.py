import argparse
from dataclasses import replace

from foedus import configure_logging
from foedus.transport import InProcessTransport, TcpServerTransport
from config import CONFIGS
from model import CLASSES


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='FedAvg', choices=CONFIGS, help='Configuration of the run (config.py)')
    parser.add_argument('--clients', type=int, help='Number of clients (default: the one in the configuration)')
    parser.add_argument('--rounds', type=int, help='Number of rounds (default: the one in the configuration)')
    parser.add_argument('--validation-fold', type=int,
                        help='Evaluate on this part (0, 1, ...) of the training data instead of the test data')
    parser.add_argument('--tag', help='Suffix for the run folder in results/runs/')
    parser.add_argument('--inprocess', action='store_true',
                        help='Run the clients in this process instead of waiting for them on TCP')
    args = parser.parse_args()
    configure_logging()

    server_address = ('localhost', 12345)

    config = CONFIGS[args.config]
    config = replace(config, number_clients=args.clients or config.number_clients,
                     number_rounds=args.rounds or config.number_rounds)
    if args.validation_fold is not None:
        config = replace(config, validation_fold=args.validation_fold)

    # Server creation and execution
    server = config.create_server(args.config, class_names=CLASSES)
    server.set_run_tag(args.tag)
    server.set_run_metadata(dataset='EMNIST federated (digits)')
    server.enable_evaluations_plots(True)
    if args.inprocess:
        from client import make_client
        server.run(InProcessTransport([make_client(i, config) for i in range(config.number_clients)]))
    else:
        server.run(TcpServerTransport(server_address))
