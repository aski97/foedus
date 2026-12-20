import argparse
from dataclasses import replace

from foedus import configure_logging
from foedus.centralized import CentralizedLearning
from config import CENTRALIZED
from data import describe_source, load_client_data
from model import CLASSES


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', type=int,
                        help='Training length, in blocks of local_epochs epochs (default: from the configuration)')
    parser.add_argument('--validation-fold', type=int,
                        help='Evaluate on this part (0, 1, ...) of the training data instead of the test data')
    parser.add_argument('--tag', help='Suffix for the run folder in results/runs/')
    args = parser.parse_args()
    configure_logging()

    config = replace(CENTRALIZED, number_rounds=args.rounds or CENTRALIZED.number_rounds)
    if args.validation_fold is not None:
        config = replace(config, validation_fold=args.validation_fold)
    data = {i: load_client_data(i, config.number_clients) for i in range(config.number_clients)}

    baseline = CentralizedLearning(config, data, class_names=CLASSES)
    baseline.set_run_tag(args.tag)
    baseline.set_run_metadata(dataset='EMNIST federated (digits)', data_source=describe_source())
    baseline.run()
