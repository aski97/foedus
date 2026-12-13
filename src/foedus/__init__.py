"""
foedus: federated learning, from simulation to deployment.

*Foedus* is Latin for "pact": the root of *federated*. Independent parties agree on common rules to learn
together, while each keeps its own data.

    from foedus import FederatedServer, FederatedClient, TrainingConfig, RunConfig, ALGORITHMS
    from foedus.transport import InProcessTransport, TcpServerTransport, TcpClientTransport
"""
from .aggregation import ALGORITHMS, AggregationAlgorithm
from .client import FederatedClient
from .messages import ClientReport, ClientUpdate, FinalModel, GlobalModel, LocalUpdate
from .run_config import RunConfig
from .server import FederatedServer
from .training import TrainingConfig

__all__ = ['ALGORITHMS', 'AggregationAlgorithm', 'ClientReport', 'ClientUpdate', 'FederatedClient',
           'FederatedServer', 'FinalModel', 'GlobalModel', 'LocalUpdate', 'RunConfig',
           'TrainingConfig']
