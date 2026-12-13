# Ultracortex EEG

Six clients, one per subject, with imagined movements of the left and right hand recorded with a low-cost headset, the
OpenBCI Ultracortex (16 dry electrodes).

> [!IMPORTANT]
> These recordings have acquisition defects and cannot be decoded: every method we tried stays close to chance. The
> experiment has no benchmarks: it is kept as the source of the defects studied in
> [noisy clients](../noisy_clients/README.md).

## Data quality

`qc.py` checks every raw recording of the
[original dataset](https://github.com/aski97/Ultracortex-EEG-2024-Dataset) and writes `dataset/raw_qc.csv`. Only 261
of the 924 trials are usable. The main defects are:

- **Timing**: trials of nominally 3 seconds last from about 2.2 to about 9 seconds.
- **Degenerate trials**: in 141 trials almost all the channels carry the same signal, or none.
- **Bad channels**: some electrodes are saturated or have no contact.

## Run

Requires `uv sync --extra eeg`. From this folder:

```bash
uv run python server.py --inprocess
```

All the settings are in [config.py](config.py). `centralized.py` trains the same model on the data of all the subjects
together, for as many epochs as each of them; `--rounds` changes the length.

Over TCP, start `uv run python server.py` and then `./start_clients.sh`, which opens every client in its own xterm
window.
