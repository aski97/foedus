"""Configuration of a run: everything that determines it, except the data and the way the clients are reached."""
from dataclasses import dataclass, field

from .aggregation import AggregationAlgorithm, FedAvg
from .client import FederatedClient
from .server import FederatedServer
from .training import TrainingConfig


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

    def __post_init__(self):
        for name in ('number_clients', 'number_rounds', 'local_epochs'):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1: got {getattr(self, name)}")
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

    def create_client(self, client_id: int | str, data: tuple, info: dict | None = None) -> FederatedClient:
        """See FederatedClient for the parameters."""
        client = FederatedClient(self.training, client_id, data, self.local_epochs, info=info)
        if self.seed is not None:
            client.set_seed(self.seed)
        return client

    def settings(self) -> dict:
        """The configuration as plain values, to save with the results (the model is saved by the server)."""
        return {'number_clients': self.number_clients, 'number_rounds': self.number_rounds,
                'local_epochs': self.local_epochs, 'algorithm': self.algorithm.__name__,
                'algorithm_params': dict(self.algorithm_params), 'seed': self.seed,
                'training': self.training.settings()}
