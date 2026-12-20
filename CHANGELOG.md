# Changelog

Versions follow [semantic versioning](https://semver.org). Planned work is in the [roadmap](ROADMAP.md).

## 0.1.0 (unreleased)

First version under the name foedus.

### Added
- The same server and client code runs as a simulation in one process or over TCP, with identical results for
  seeded runs.
- Ten aggregation algorithms: FedAvg, FedSGD, FedMiddleAvg, FedAvgMomentum, FedAdagrad, FedAdam, FedYogi, FedMedian,
  FedTrimmedMean and FedRep.
- Detection of clients that disconnect or stop answering over TCP.
- Every run is saved with its configuration, timing and metrics; the `foedus-results` command compares, plots and
  promotes runs to benchmarks.
- Model and training settings are defined once, in a `TrainingConfig` shared by the clients and the centralized
  baseline.
- `RunConfig` describes a whole run (training, clients, rounds, algorithm, seed). An experiment lists its configurations
  by name, and every run is saved with its configuration and its model.
- Validation data: with `validation_fold` in the `RunConfig` a run is evaluated on a part of the training data,
  to choose parameters without looking at the test data.
- The centralized baseline uses the configuration and the clients of the federation, and is saved like any other run.
- The server logs the accuracy of the global model during the run.
- Every run saves its costs: training time, evaluation time and bytes exchanged, for every client and round. The
  centralized baseline saves its times and the size of the data that the clients would have to send.
- The server and the clients check at the first round that they are training the same model, and clients with different
  training settings are reported.
- Experiments: EMNIST, BNCI2014_001, Ultracortex EEG and noisy clients.

### Changed
- The project is a Python package, `foedus`, managed with uv.
- Local training and evaluation are about 3 to 6 times faster.
- Aggregation algorithms receive the list of `ClientUpdate` sent by the clients, instead of a dictionary.
- foedus no longer configures the logging of the application when it is imported: `configure_logging()` shows the
  progress of the runs and sets how much TensorFlow writes. TensorFlow errors are no longer hidden.

### Fixed
- FedSGD, FedAvgMomentum, FedAdagrad, FedAdam, FedYogi and FedRep now follow the original papers.
- The server optimizers no longer apply their step to the BatchNormalization statistics, which are averaged.
- The state of the client optimizer is reset at every round.
- With a seed, the clients no longer shuffle their data all in the same order: each one derives its own seed.
- The seed of a run no longer changes the random state of Python and NumPy in the application, and clients sharing a
  process can be prepared in any order or at the same time.
- The regularization of the model is included in the training loss.
- The reported loss is the mean over the samples, not over the batches.
- `foedus-results combine` saves the total time of both runs, not only of the second one, and refuses runs that are not
  the continuation of each other and output folders that already exist.
