"""Transport for clients that live in the server's process: requests are direct method calls."""
import copy

from ..messages import ClientReport, ClientUpdate, FinalModel, GlobalModel, arrays_bytes
from .base import ClientProxy, ServerTransport


class InProcessClientProxy(ClientProxy):
    """
    Calls the client directly. Requests and replies are copied, so that neither side can modify the other's
    arrays: as over a network, the client works on its own copy of the global model.
    Nothing is transmitted: the traffic is the size of the arrays that a network would carry.
    """

    def __init__(self, client):
        self.client = client
        self.bytes_to_client = 0
        self.bytes_from_client = 0

    def fit(self, request: GlobalModel) -> ClientUpdate:
        return self._call(self.client.fit, request)

    def finish(self, request: FinalModel) -> ClientReport:
        return self._call(self.client.finish, request)

    def _call(self, method, request):
        reply = copy.deepcopy(method(copy.deepcopy(request)))
        self.bytes_to_client += arrays_bytes(request)
        self.bytes_from_client += arrays_bytes(reply)
        return reply


class InProcessTransport(ServerTransport):
    """
    Simulation in a single process, without network: fast and simple to debug, for experiments with many
    configurations. Clients run one at a time (a round lasts the sum of their times); results are the same as over
    a network when the clients are seeded (FederatedClient.set_seed).
    """
    name = 'in_process'

    def __init__(self, clients: list):
        self.clients = list(clients)

    def connect(self, number_clients: int) -> list[ClientProxy]:
        if number_clients != len(self.clients):
            raise ValueError(f"The server expects {number_clients} clients, {len(self.clients)} were given")
        for client in self.clients:
            client.prepare()
        return [InProcessClientProxy(client) for client in self.clients]

    def call_all(self, clients, call) -> list:
        # one client at a time: clients share the process (TensorFlow runtime, CPU threads)
        return [call(client) for client in clients]
