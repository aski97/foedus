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
- [ ] Clients that join or leave during the training
- [ ] Checkpoints, to resume an interrupted run
- [ ] New algorithms for heterogeneous data: FedProx and SCAFFOLD

**Running experiments**
- [ ] Stop conditions: target accuracy reached, no more improvement, time limit
- [ ] Studies: run several configurations and seeds with one command, and summarize them in a table
- [ ] Search of the best parameters on validation data

**Library**
- [ ] Simpler interface for writing a custom aggregation algorithm
- [ ] Logging configured by the application, not by the library
- [ ] Choice of the client profiling mode from the server

**Performance**
- [ ] Limit the CPU threads of each client, to run many clients in parallel on one machine
- [ ] Send the global model in single precision, to halve the data sent to the clients

**Experiments**
- [ ] Save the centralized baseline like any other run, to compare it directly with the federated results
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
- [ ] Compression of the model updates for slow networks
- [ ] Docker images for server and clients
- [ ] Monitoring of a running federation

## Backlog

- [ ] Documentation website
