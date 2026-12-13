import argparse
from dataclasses import replace

from foedus.centralized import CentralizedLearning
from config import CENTRALIZED
from data import load_subject
from model import CLASSES


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', type=int,
                        help='Training length, in blocks of local_epochs epochs (default: from the configuration)')
    parser.add_argument('--tag', help='Suffix for the run folder in results/runs/')
    args = parser.parse_args()

    config = replace(CENTRALIZED, number_rounds=args.rounds or CENTRALIZED.number_rounds)
    data = {i: load_subject(i) for i in range(config.number_clients)}

    baseline = CentralizedLearning(config, data, class_names=CLASSES)
    baseline.set_run_tag(args.tag)
    baseline.set_run_metadata(dataset='Ultracortex EEG 2024')
    baseline.run()
