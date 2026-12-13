# BNCI2014_001

Nine clients, one per subject, learn to tell whether a person is imagining to move the left or the right hand, from
their EEG.

## Run

Requires `uv sync --extra eeg`. From this folder:

```bash
uv run python server.py --inprocess [--config FedAvg] [--rounds 32] [--tag TAG]
```

`--config` chooses one of the configurations in [config.py](config.py), which contains all the settings of the
experiment.

Over TCP, start `uv run python server.py` and then `./start_clients.sh`, with the same `--config`: it runs the 9 clients
in background with their logs in `client_logs/`. `centralized.py` trains the same model on the data of all the subjects
together, for as many epochs as each of them; `--rounds` changes the length.

## Data and model

[BNCI2014_001](https://neurotechx.github.io/moabb/generated/moabb.datasets.BNCI2014_001.html#moabb.datasets.BNCI2014_001)
contains the EEG of 9 subjects, recorded with 22 electrodes at 250 Hz while they imagined moving the left hand, the
right hand, the feet or the tongue. Here only the two hands are used.

Each trial is filtered at 8–35 Hz, reduced to the covariance between its channels and projected on the tangent space:
253 values, classified by a linear model ([model.py](model.py)). The features are already in `dataset/`;
`prepare_dataset.py` computes them again from the original recordings.
