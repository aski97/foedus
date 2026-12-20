# Roadmap

foedus is under active development and has no stable release yet: the API can change at any time.
This page lists what is still to be done; what is already available is in the [changelog](CHANGELOG.md).

| Version | Goal | Status |
|---|---|---|
| [0.1.0](#010-the-framework) | A complete framework to study federated learning in simulation | In progress |
| [0.2.0](#020-deployment) | Safe and reliable runs on real devices | Planned |

Ideas without a version are in the [backlog](#backlog).

## 0.1.0: The framework

**Federated learning**
- [ ] Client sampling: only some of the clients take part in each round
- [ ] Clients that join or leave during the training (today a run stops if a client is lost)
- [ ] Checkpoints, to resume an interrupted run
- [ ] New algorithms for heterogeneous data: FedProx and SCAFFOLD

**Running experiments**
- [ ] Stop conditions: target accuracy reached, no more improvement, time limit
- [ ] Studies: run several configurations and seeds with one command, and summarize them in a table
- [ ] Comparison of the results over several seeds, with mean and deviation, instead of single runs
- [ ] Final weights of the model saved with every run
- [ ] Accuracy of the locally trained models: save it, to show the effect of the aggregation, or stop measuring it
- [ ] Search of the best parameters on validation data

**Library**
- [ ] Simpler interface for writing a custom aggregation algorithm
- [ ] Logging configured by the application, not by the library
- [ ] `foedus-results combine`: total time and costs of both runs in `config.json`, not only those of the second one
- [ ] Client tests that use only the public methods, so that the internal code can change freely

**Performance**
- [ ] Limit the CPU threads of each client, to run many clients in parallel on one machine
- [ ] Send the global model in single precision, to halve the data sent to the clients

**Experiments**
- [ ] Benchmarks of every algorithm, with parameters tuned on each dataset
- [ ] BNCI2014_001: personalized models for the most difficult subjects
- [ ] Noisy clients: measure the effect of each type of defect separately

## 0.2.0: Deployment

**Security**
- [ ] Safe message format in place of pickle
- [ ] Encrypted connections (TLS) and client authentication

**Reliability**
- [ ] Protocol version in the messages, to detect incompatible clients
- [ ] Training configuration sent by the server, so that clients only have to provide their data
- [ ] Maximum message size
- [ ] Time limit when waiting for the clients to connect

**Devices and networks**
- [ ] New transports, such as gRPC and MQTT
- [ ] Transport chosen from the address, such as `tcp://host:port`, without changing the programs
- [ ] Compression of the model updates for slow networks
- [ ] Docker images for server and clients
- [ ] Monitoring of a running federation

**Machine learning frameworks**
- [ ] Models independent of TensorFlow/Keras, behind a common interface
- [ ] PyTorch support

## Backlog

- [ ] Documentation website
- [ ] Parameters and operations (FLOPs) of the model, and comparison of the time and bytes that runs need to reach an
      accuracy
- [ ] Tasks other than classification, such as regression
- [ ] To be evaluated: a separate class for each type of local update, to simplify the client and make algorithms with
      client-side logic, such as FedProx and SCAFFOLD, easier to add
