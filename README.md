# foedus

**Federated learning for TensorFlow/Keras: simulate it in one process, then run the same code over a network.**

In federated learning several clients train a model together without sharing their data: each one trains on its own
data and sends only the model updates to a server, which combines them.

![The server sends the global model to the clients through a transport, in process or TCP, and receives their updates](docs/images/overview.svg)

## Why foedus

- **One codebase**: the same client and server run as a fast simulation or as separate processes over TCP.
- **Reproducible**: with a fixed seed, simulation and TCP give identical results.
- **Ten aggregation algorithms**, implemented from the original papers and easy to extend.
- **Every run is saved** with its settings and metrics, ready to be compared and plotted.

## Quick start

You need [uv](https://docs.astral.sh/uv/), which also installs Python 3.12.

```bash
git clone https://github.com/aski97/foedus.git
cd foedus
uv sync
uv run python examples/quickstart.py
```

In the [example](examples/quickstart.py), five clients learn to recognize handwritten digits. The training is defined
once, and each client adds its own data:

```python
config = TrainingConfig(
    model=build_model,
    optimizer=keras.optimizers.SGD(0.1),
    loss=keras.losses.CategoricalCrossentropy(),
)
clients = [FederatedClient(config, client_id=i, data=load_data(i)) for i in range(5)]
```

The server chooses the algorithm and how to reach the clients:

```python
configure_logging()  # show the progress of the run

server = FederatedServer(build_model, number_clients=5, number_rounds=20)
server.set_aggregation_algorithm(FedAvg())

server.run(InProcessTransport(clients))             # simulation
server.run(TcpServerTransport(("0.0.0.0", 12345)))  # or a real network
```

The [guide](docs/guide.md) explains every option.

## Algorithms

| Goal | Algorithms |
|---|---|
| Averaging | FedAvg, FedSGD, FedMiddleAvg |
| Server-side optimization | FedAvgMomentum, FedAdagrad, FedAdam, FedYogi |
| Robustness to anomalous clients | FedMedian, FedTrimmedMean |
| Personalized models | FedRep |

Formulas, parameters and papers are in [docs/algorithms.md](docs/algorithms.md).

## Experiments

| Experiment | Task | Clients |
|---|---|---|
| [EMNIST](experiments/emnist/README.md) | Handwritten digits, one writer per client | 10 |
| [BNCI2014_001](experiments/bnci2014_001/README.md) | Imagined hand movements from EEG, one subject per client | 9 |
| [Ultracortex EEG](experiments/ultracortex_eeg/README.md) | The same task with a low-cost headset and real acquisition defects | 6 |
| [Noisy clients](experiments/noisy_clients/README.md) | Effect of clients with defective data | 9 |

### Case study: noisy clients

What happens to a federation when some clients record bad data? We injected the defects measured on a low-cost EEG
headset into a clean dataset and compared two remedies. In our tests, robust aggregation made the results of the clean
clients worse than plain FedAvg, while a simple quality control on each client almost removed the damage.
[Read the study](experiments/noisy_clients/README.md).

## Documentation

- [Guide](docs/guide.md): servers, clients, transports, costs and results
- [Architecture](docs/architecture.md): how foedus works and how to add a transport
- [Algorithms](docs/algorithms.md): formulas, parameters and papers

## Status

foedus is under active development: the API can still change. TCP connections are not encrypted or authenticated yet,
so use them only between machines you trust. See the [roadmap](ROADMAP.md) and the [changelog](CHANGELOG.md).

## About

*Foedus* is Latin for "pact", the root of *federated*. The project started as a thesis and is released under the
[Apache 2.0 license](LICENSE).
