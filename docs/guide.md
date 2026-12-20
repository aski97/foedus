# Guide

How to write a server and its clients, run them and read the results. For a complete program see
[examples/quickstart.py](../examples/quickstart.py).

* [Installation](#installation)
* [Training configuration](#training-configuration)
* [Client](#client)
* [Server](#server)
* [Running](#running)
* [Run configurations](#run-configurations)
* [Validation data](#validation-data)
* [Centralized baseline](#centralized-baseline)
* [Messages](#messages)
* [Reproducible runs](#reproducible-runs)
* [Results](#results)
* [Costs](#costs)
* [Limits](#limits)

## Installation

foedus requires Python 3.12 and is managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync                # core
uv sync --extra eeg    # + EEG experiments
uv sync --all-extras   # + EEG experiments and model diagrams
uv run pytest          # tests
uv run pre-commit install   # once per clone: checks the end of files at every commit
```

With pip: `pip install -r requirements.txt && pip install -e .`. The file is generated from the lock file:
`uv export --format requirements-txt --no-hashes --all-extras --no-dev --no-emit-project -o requirements.txt`.

## Training configuration

A `TrainingConfig` says what is trained and how. The clients share it, and so does the
[centralized baseline](#centralized-baseline).

```python
config = TrainingConfig(
    model=build_model,
    optimizer=keras.optimizers.Adam(0.002),
    loss=keras.losses.CategoricalCrossentropy(),
)
```

| Field | Value | Default |
|---|---|---|
| `model` | function that builds the Keras model | required |
| `optimizer` | Keras optimizer; every client uses its own copy | required |
| `loss` | Keras loss | required |
| `metric` | Keras metric | categorical accuracy |
| `batch_size` | batch size of training and evaluation | 32 |

A configuration cannot be modified. For a client that needs other settings, such as a slow device, make a copy:

```python
from dataclasses import replace

slow_device = replace(config, batch_size=8)
```

## Client

```python
client = FederatedClient(config, client_id=0, data=(x_train, x_test, y_train, y_test), local_epochs=5)
```

| Argument | Value | Default |
|---|---|---|
| `config` | training configuration | required |
| `client_id` | number or name, different for every client | required |
| `data` | `x_train, x_test, y_train, y_test`, with one-hot labels | required |
| `local_epochs` | training epochs per round | 1 |
| `info` | dictionary saved with the results | empty |

The training data is shuffled at every epoch; `shuffle_dataset_each_epoch(False)` disables it.

## Server

```python
server = FederatedServer(build_model, number_clients=5, number_rounds=20)
```

| Argument | Value | Default |
|---|---|---|
| `model` | function that builds the model, the same as the clients | required |
| `number_clients`, `number_rounds` | size and length of the training | required |
| `class_names` | names shown in the confusion matrix, one per class | class numbers |
| `save_weights_path` | where to save the final model | not saved |

Optional settings, to call before `run`:

| Method | Effect |
|---|---|
| `set_aggregation_algorithm(algorithm)` | [Aggregation algorithm](algorithms.md) (default: FedAvg) |
| `load_initial_weights(path)` | Start from a saved model |
| `enable_evaluations_plots(value)` | Save the plots of the run (default: enabled) |
| `set_results_dir(path)` | Where the runs are saved (default: `results/` next to the program) |
| `set_run_tag(tag)` | Suffix of the run's folder |
| `set_run_metadata(**metadata)` | Extra information saved with the run |

`foedus.ALGORITHMS` maps the names of the algorithms to their classes.

### When client and server differ

Over a network every machine builds its model and settings from its own code, so they can differ by mistake. At the
first round foedus checks them:

| Difference | What happens |
|---|---|
| Model | The client stops before training and lists the differences. Over TCP they are shown on the client; the server only sees that it disconnected |
| Optimizer, loss, metric, batch size, [validation fold](#validation-data) | The training continues. The server logs a warning if the clients differ from each other or from its [run configuration](#run-configurations). The settings of every client are saved with the run |
| Local epochs | Nothing: every client can have its own |

## Running

The server reaches the clients through a transport.

**In process**, for simulations: the clients are objects in the server's process and run one at a time.

```python
from foedus.transport import InProcessTransport

server.run(InProcessTransport(clients))
```

**TCP**, for separate processes or machines: the clients work in parallel.

```python
from foedus.transport import TcpClientTransport, TcpServerTransport

# on the server
server.run(TcpServerTransport(("0.0.0.0", 12345)))

# on every client
TcpClientTransport((server_host, 12345)).run(client)
```

The run starts when all the clients are connected. `TcpServerTransport(address, reply_timeout=seconds)` stops it if a
client does not answer in time. To add another protocol see [Architecture](architecture.md#adding-a-transport).

> [!WARNING]
> TCP messages are serialized with pickle and are neither encrypted nor authenticated: use them only between machines
> you trust.

## Run configurations

To compare several ways of training, describe each one with a `RunConfig` and give it a name. `dataclasses.replace`
derives a configuration from another, so that only the differences are written:

```python
from dataclasses import replace

from foedus import RunConfig
from foedus.aggregation import FedAdam

BASE = RunConfig(training=config, number_clients=5, number_rounds=20, local_epochs=5, seed=1)

CONFIGS = {
    "FedAvg": BASE,
    "FedAdam": replace(BASE, algorithm=FedAdam, algorithm_params={"learning_rate": 0.03}),
    "FedAvg_long": replace(BASE, number_rounds=100),
}
```

| Field | Value | Default |
|---|---|---|
| `training` | [training configuration](#training-configuration) | required |
| `number_clients`, `number_rounds` | size and length of the training | required |
| `local_epochs` | training epochs of a client in each round; not used by FedSGD and FedRep | 1 |
| `algorithm`, `algorithm_params` | class of the algorithm and its parameters | FedAvg |
| `seed` | makes the run [reproducible](#reproducible-runs) | not set |
| `validation_fold`, `validation_folds` | evaluate on [validation data](#validation-data): which part, out of how many | not set, 4 |

A configuration creates the server and the clients:

```python
for name, run_config in CONFIGS.items():
    server = run_config.create_server(name)
    clients = [run_config.create_client(i, load_data(i)) for i in range(run_config.number_clients)]
    server.run(InProcessTransport(clients))
```

The name and the values of the configuration are saved with the results. Over TCP, server and clients must use the same
configuration.

## Validation data

Parameters chosen by looking at the test data make the results look better than they are. With `validation_fold` the
training data of every client is divided into `validation_folds` parts with the same proportions of the classes: the
model is evaluated on one part and trained on the others. The test data is not used.

```python
folds = [replace(BASE, validation_fold=i) for i in range(BASE.validation_folds)]
```

Choose the parameters with the best mean over the folds, then train once without `validation_fold`: on all the training
data, evaluated on the test data. The parts are the same for every seed and configuration, so the results can be
compared.

These runs have `_val<fold>` in their name and cannot be promoted to benchmarks or combined with runs evaluated on the
test data. The programs of the experiments have the option `--validation-fold`; over TCP, give it to the server and to
the clients.

The data is divided after its preparation: statistics computed on the training data, such as the mean used to
standardize it, also include the validation part.

## Centralized baseline

To know how much the federation costs in accuracy, train the same model on the data of all the clients together, with
the same [run configuration](#run-configurations):

```python
from foedus.centralized import CentralizedLearning

data = {i: load_data(i) for i in range(BASE.number_clients)}
CentralizedLearning(BASE, data).run()
```

The model is trained for `number_rounds` × `local_epochs` epochs, as many as each client of the federation, and evaluated
on every client after each block of `local_epochs`. The algorithm is ignored. The results are saved like those of any
other run, and the options of the [server](#server) about the results (folder, tag, metadata, plots) work here too.

The baseline often needs fewer epochs: the saved curve shows when it stops improving. To shorten it, change the
configuration: `replace(BASE, number_rounds=8)`. For a benchmark, choose the length on
[validation data](#validation-data), not on the test data.

## Messages

foedus does not configure the logging of the application: without a call, it shows only warnings and errors. To see
the progress of the runs, call once at the start of the program:

```python
from foedus import configure_logging

configure_logging()                                   # foedus: INFO, TensorFlow: WARNING
configure_logging("WARNING", framework_level="ERROR")  # quieter
```

`level` is for the messages of foedus, `framework_level` for those of TensorFlow. The C++ messages that TensorFlow
prints while it is imported follow the `TF_CPP_MIN_LOG_LEVEL` environment variable, which must be set before
TensorFlow is imported. If the application has not set it, foedus sets it to `2` (only errors), which takes effect
when foedus is imported before TensorFlow.

## Reproducible runs

Call `set_seed(seed)` on the server and on every client, or use the `seed` of a
[run configuration](#run-configurations). The seed is the same for everybody: every client derives its own from it and
from its id. The result then does not depend on the transport or on the order of the clients.

## Results

`server.run` returns the folder of the run, `results/runs/<timestamp>_<id>_<name>_<rounds>r_<clients>c[_tag]/`. The
id is random, so that runs executed in parallel are never mixed up. The name is the one of the
[run configuration](#run-configurations), or the algorithm.

| File | Content |
|---|---|
| `config.json` | run configuration (as requested), algorithm, client settings, transport, timing, total [costs](#costs), versions and summary |
| `model.json` | layers and parameters of the model |
| `accuracy.npy`, `loss.npy` | mean over the clients, one value per round (round 0 is the initial model) |
| `clients/` | the same values for every client, and its [costs](#costs) |
| `confusion_matrix.npy` | final confusion matrix |
| `plots/` | plots, if enabled |

Runs are not tracked by git. The ones worth keeping are promoted to `results/benchmarks/`, which is tracked.
The `foedus-results` command works on both:

```bash
uv run foedus-results compare experiments/emnist                   # table of benchmarks and runs
uv run foedus-results compare experiments/emnist --run latest      # against the benchmarks of the same size
uv run foedus-results show <run> [--rounds 8 24] [--clients]       # metrics of one run
uv run foedus-results plot experiments/emnist [--runs] [--save DIR]
uv run foedus-results promote experiments/emnist latest [--name N] # run -> benchmark
uv run foedus-results combine <first_run> <resumed_run> <output>   # join two parts of a training
```

`combine` needs two runs of a federation with the same clients, where the second one started from the final model of the
first, and writes the result in a new folder. Times and bytes are summed and the peak memory is the larger of the two;
the values known for only one of the two runs are left out.

## Costs

Every run saves what it costs, for every client and round, in `clients/`:

| File | Meaning |
|---|---|
| `training_time_s.npy` | time of the local update |
| `evaluation_time_s.npy` | time of the evaluations of the received model and of the locally trained one |
| `bytes_to_client.npy`, `bytes_from_client.npy` | bytes sent to the client and received from it |

Each file has one row per client, in the order of `config.json`, and one column per round. `config.json` contains the
totals of every client; its bytes also include the final model and the last report.

- The first round is slower, because TensorFlow compiles the model: compare the clients on the following ones.
- In a simulation the bytes are the size of the arrays, without what a network adds. The times depend on the machine,
  not on the devices that are simulated.
- `peak_memory_mb`, in `config.json`, is the maximum memory of the whole process of the client, TensorFlow included.
  In a federation it is available only over TCP, with one process per client: in a simulation the clients share the same
  process.
- A measure that is missing or not valid is left out, or `NaN` in the files. It never stops the training.

A [centralized](#centralized-baseline) run has no clients that train, so the two files of the times are in the main
folder, with one value per round, and the totals and `peak_memory_mb` are under `costs` in `config.json`. For every
client, `training_data_bytes` is the size of the data it would have to send to train in one place: it counts the arrays
given to the training, which can be larger or smaller than the original files.

To compare the two:

```python
centralized = np.load(f"{centralized_run}/training_time_s.npy").sum()
federated = np.load(f"{federated_run}/clients/training_time_s.npy")  # (clients, rounds)
federated.max(axis=0).sum()  # on real devices the clients train together: each round lasts as long as the slowest
federated.sum()              # computation of all the clients
```

To find out which operations are slow, use a dedicated tool such as the
[TensorFlow profiler](https://www.tensorflow.org/guide/profiler).

## Limits

- All the clients take part in every round. If one disconnects, the run stops.
- A round lasts as long as its slowest client.

The [roadmap](../ROADMAP.md) lists what is planned.
