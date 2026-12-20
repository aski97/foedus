"""
foedus: federated learning, from simulation to deployment.

*Foedus* is Latin for "pact": the root of *federated*. Independent parties agree on common rules to learn
together, while each keeps its own data.

    from foedus import FederatedServer, FederatedClient, TrainingConfig, RunConfig, ALGORITHMS, configure_logging
    from foedus.transport import InProcessTransport, TcpServerTransport, TcpClientTransport

    configure_logging()  # show the progress of the runs
"""
import os

# TensorFlow prints its C++ messages while it is imported: keep only the errors, unless the application chose
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from .aggregation import ALGORITHMS, AggregationAlgorithm
from .client import FederatedClient
from .log import configure_logging
from .messages import ClientReport, ClientUpdate, FinalModel, GlobalModel, LocalUpdate
from .run_config import RunConfig
from .server import FederatedServer
from .training import TrainingConfig

__all__ = ['ALGORITHMS', 'AggregationAlgorithm', 'ClientReport', 'ClientUpdate', 'FederatedClient',
           'FederatedServer', 'FinalModel', 'GlobalModel', 'LocalUpdate', 'RunConfig',
           'TrainingConfig', 'configure_logging']
