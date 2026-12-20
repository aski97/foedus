# Architecture

foedus separates **what** server and clients do (the federated protocol) from **how** their messages travel (the
transport). The same `FederatedServer` and `FederatedClient` run in a single process for a simulation or on
different machines for a deployment; a new communication protocol only needs a new transport.

```
┌──────────────────────────────────────────────────────────────────────┐
│ Logic (no I/O)                                                       │
│   FederatedServer.run(transport)  ← the federated protocol, once     │
│   FederatedClient.fit / finish    ← data, model, local update        │
├──────────────────────────────────────────────────────────────────────┤
│ Messages (foedus.messages, plain data classes)                       │
│   GlobalModel(weights, ...) → ClientUpdate(weights, gradients, ...)  │
│   FinalModel(weights)          → ClientReport(evaluations, ...)      │
├──────────────────────────────────────────────────────────────────────┤
│ ClientProxy: one client, wherever it is                              │
│   fit(GlobalModel) -> ClientUpdate    finish(FinalModel) -> Report   │
├──────────────────────────────────────────────────────────────────────┤
│ Transports (foedus.transport)                                        │
│   in_process: direct method calls   tcp: framing + codec (pickle)    │
└──────────────────────────────────────────────────────────────────────┘
```

## The federated protocol

`FederatedServer.run(transport)`:

1. builds the initial global model (reproducible with `set_seed`);
2. `transport.connect(number_clients)` waits for the clients and returns one `ClientProxy` per client;
3. for every round: sends `GlobalModel` to every client with `transport.call_all`, aggregates the `ClientUpdate`s
   in client id order (so the result does not depend on the connection order) and replaces the global model.
   The first `GlobalModel` also carries the instructions for the clients (the local update required by
   the aggregation algorithm, `AggregationAlgorithm.client_instructions()`) and a description of the server's model;
   the first `ClientUpdate` carries the settings of the client. Every `ClientUpdate` also carries the accuracy and the
   loss of the model the client received, so the server can follow the training while it runs, and the time spent in
   training and evaluation. The server adds the bytes exchanged and keeps the costs of every round (`costs.py`);
4. sends `FinalModel`, collects the `ClientReport`s, closes the transport and puts the results together in a
   `CompletedRun`, which is saved, plotted and summarized (`results/`).

`FederatedClient` answers:

- `fit(GlobalModel)`: evaluates the received model on the local test or validation data, runs the local update starting
  from it (`LocalUpdate.TRAIN`: local epochs; `GRADIENT`: full gradient, no training; `FEDREP`: personal head, then
  shared base) and returns the update;
- `finish(FinalModel)`: evaluates the final model and returns every evaluation (accuracy, loss, confusion matrices
  of every global and locally trained model) and, over a network, the memory used.

Before the first request the transport calls `prepare()`, which builds the model, once.

## Agreement between the parties

Each party builds its model from its own code. `compatibility.py` checks them at the first round:

- the client compares its model with the server's description and raises an error if they differ. Weights with the same
  shapes are not enough: two networks with different activations could be averaged, but the result is meaningless;
- the server compares the training settings of the clients and the data they are evaluated on, with each other
  and with its `RunConfig` if it has one, and logs a warning if they differ, because it can be a choice.

`TrainingConfig` (`training.py`) holds the model and the training settings. The server receives only the model: the
optimizer of the clients does not concern it.

`RunConfig` (`run_config.py`) describes a whole run: the `TrainingConfig`, the number of clients and rounds, the
algorithm and the seed. It creates the server and the clients, which do not depend on it. It does not contain the data
and the transport, so the same configuration works in a simulation and over a network.

## Centralized baseline

`CentralizedLearning` (`centralized.py`) takes the same `RunConfig` and the data of the same clients. To keep the
comparison fair, it uses the same code as the federation for:

- training and evaluating the model: `ModelTrainer` (`training.py`), also used by `FederatedClient`;
- computing and saving the results: `RecordedRun` (`results/recorded_run.py`), the base class of `FederatedServer` too,
  which saves a `CompletedRun` (`results/completed_run.py`) whatever the kind of run.

## Reproducibility

Every party (server, client, centralized baseline) keeps everything random in a `Randomness` (`randomness.py`).
`set_seed(seed)` gives it a seed, which makes TF operations deterministic and the party reproducible:

- the server builds the initial model in the scope of its `Randomness`;
- every client derives its own seed from the one of the run and from its id, so that the clients do not shuffle their
  data in the same order. It builds its model in the scope of its `Randomness` in `prepare()` (e.g. dropout seeds),
  and shuffles its data with its generator.

Keras draws the random values of a model when the model is built, so that is the code run in the scope: one scope at
a time, and the random state of Python and NumPy is restored afterwards. The global seed of TensorFlow stays set, so
that random operations without their own seed remain reproducible. So a run does not depend on the transport, on the
order in which clients are prepared and run, or on what ran before in the process: TCP and in-process runs of the
same seeded configuration give bit-identical models and evaluations (`tests/test_transport_equivalence.py`).

## Transports

`foedus/transport/base.py` defines the interfaces:

- `ClientProxy`: `fit(GlobalModel) -> ClientUpdate`, `finish(FinalModel) -> ClientReport`, and the payload bytes
  exchanged with the client (`bytes_to_client`, `bytes_from_client`; `None` if the transport does not count them);
- `ServerTransport`: `connect(number_clients) -> list[ClientProxy]`, `call_all(clients, call)` (default: concurrent
  calls, one thread per client; the first failure is raised without waiting for the other clients) and `close()`;
  its `name` is stored in the run's `config.json`;
- `handle_request(client, request)`: the client side of every transport, which answers a request with the client's
  method;
- `ClientUnavailable`: raised by a proxy when its client cannot be reached anymore; the run stops.

### In process (`in_process.py`)
`InProcessTransport(clients)` calls the client objects directly, one at a time (they share the TF runtime of the
process). Requests and replies are copied, so that neither side can modify the other's arrays, as over a network.
The traffic is the size of the arrays in the messages, which a network would carry.

### TCP (`tcp.py`)
`TcpServerTransport(address)` listens and accepts `number_clients` connections; each becomes a `TcpClientProxy` that
sends a request and waits for the reply. `TcpClientTransport(server_address).run(client)` prepares the client,
connects (with retries and exponential backoff) and answers requests until the final model. Each message is framed as
4 bytes with the payload length (big endian) followed by the payload; the codec (`codec.py`, pickle by default)
converts messages to bytes.
A client whose host disappears is detected by TCP keepalive (about two minutes); a client that is alive but stops
answering is detected only with `TcpServerTransport(address, reply_timeout=seconds)`, which must be longer than the
slowest local update of a round (default: no limit). Either way the proxy raises `ClientUnavailable`.

### Adding a transport
For a new protocol (gRPC, WebSocket, MQTT, ...):

1. a `ClientProxy` whose `fit`/`finish` send the request to the client and return its reply (raise
   `ClientUnavailable` when the client is lost);
2. a `ServerTransport` whose `connect` waits for the clients and returns their proxies; override `call_all` only if
   the protocol has its own way to call many clients;
3. a client-side runner that receives requests, answers them with `handle_request(client, request)` and stops after
   `FinalModel`.

A protocol without request/response (e.g. publish/subscribe) implements the proxy with a request topic, a reply
topic and a correlation id. `FederatedServer`, `FederatedClient` and the aggregation algorithms do not change.
