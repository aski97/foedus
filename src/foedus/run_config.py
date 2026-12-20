"""Configuration of a run: everything that determines it, except the data and the way the clients are reached."""
from dataclasses import dataclass, field

from .aggregation import AggregationAlgorithm, FedAvg
from .client import FederatedClient
from .results.store import TEST_DATA
from .server import FederatedServer
from .training import TrainingConfig, validation_split


@dataclass(frozen=True)
class RunConfig:
    """
    One way to run a federation. Give a name to each configuration and derive it from another one, so that only the
    differences are written:

        BASE = RunConfig(training=..., number_clients=10, number_rounds=64, local_epochs=5, seed=1)
        CONFIGS = {
            "FedAvg": BASE,
            "FedAdam": replace(BASE, algorithm=FedAdam, algorithm_params={"learning_rate": 0.03}),
        }
    """
    training: TrainingConfig
    number_clients: int
    number_rounds: int
    local_epochs: int = 1  # training epochs of a client in each round (FedSGD and FedRep do not use it)
    algorithm: type[AggregationAlgorithm] = FedAvg
    algorithm_params: dict = field(default_factory=dict)
    seed: int | None = None  # of the server and of the clients: the same seed gives the same results
    # To choose parameters without looking at the test data: the training data of each client is divided into
    # validation_folds parts, the model is evaluated on part number validation_fold and trained on the others
    validation_fold: int | None = None  # None: train on all the training data, evaluate on the test data
    validation_folds: int = 4

    def __post_init__(self):
        for name in ('number_clients', 'number_rounds', 'local_epochs'):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1: got {getattr(self, name)}")
        if self.validation_folds < 2:
            raise ValueError(f"validation_folds must be at least 2: got {self.validation_folds}")
        if self.validation_fold is not None and not 0 <= self.validation_fold < self.validation_folds:
            raise ValueError(f"validation_fold must be between 0 and {self.validation_folds - 1}: "
                             f"got {self.validation_fold}")
        self.create_algorithm()  # wrong parameters are reported here, not when the run starts

    def create_algorithm(self) -> AggregationAlgorithm:
        """New algorithm: it has a state, so every run needs its own."""
        return self.algorithm(**self.algorithm_params)

    def create_server(self, name: str, class_names: list[str] | None = None) -> FederatedServer:
        """
        :param name: name of this configuration, saved with the results
        :param class_names: names shown in the confusion matrix (default: the class numbers)
        """
        server = FederatedServer(self.training.model, self.number_clients, self.number_rounds, class_names=class_names)
        server.set_aggregation_algorithm(self.create_algorithm())
        server.set_run_config(name, self.settings())
        if self.seed is not None:
            server.set_seed(self.seed)
        return server

    @property
    def evaluated_on(self) -> str:
        """Data that gives the accuracy and the loss of the run, saved with the results."""
        if self.validation_fold is None:
            return TEST_DATA
        return f"validation fold {self.validation_fold} of {self.validation_folds}"

    def split(self, client_id: int | str, data: tuple) -> tuple:
        """Data a client works with, given all its data: with a validation fold, the test data is left out."""
        if self.validation_fold is None:
            return data
        return validation_split(client_id, data, self.validation_fold, self.validation_folds)

    def create_client(self, client_id: int | str, data: tuple, info: dict | None = None) -> FederatedClient:
        """See FederatedClient for the parameters."""
        client = FederatedClient(self.training, client_id, self.split(client_id, data), self.local_epochs,
                                 info={**(info or {}), 'evaluated_on': self.evaluated_on})
        if self.seed is not None:
            client.set_seed(self.seed)
        return client

    def settings(self) -> dict:
        """The configuration as plain values, to save with the results (the model is saved by the server)."""
        return {'number_clients': self.number_clients, 'number_rounds': self.number_rounds,
                'local_epochs': self.local_epochs, 'algorithm': self.algorithm.__name__,
                'algorithm_params': dict(self.algorithm_params), 'seed': self.seed,
                'validation_fold': self.validation_fold, 'evaluated_on': self.evaluated_on,
                'training': self.training.settings()}
