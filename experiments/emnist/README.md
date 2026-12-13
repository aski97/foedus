# EMNIST

Ten clients learn to recognize handwritten digits. Each client has the digits of a single writer, so the data differs
from client to client, as in a real federation.

## Run

From this folder:

```bash
uv run python server.py --inprocess [--config FedAvg] [--clients 10] [--rounds 8] [--tag TAG]
```

`--config` chooses one of the configurations in [config.py](config.py), which contains all the settings of the
experiment: one for each algorithm. To try something new, add a configuration there.

Over TCP, start the server and then one client per id (0, 1, 2, ...):

```bash
uv run python server.py --clients 3 --rounds 2 &
for i in 0 1 2; do uv run python client.py $i --local-epochs 2 & done; wait
```

This is a quick check of the connection: two rounds of two epochs are not enough to learn. For a real training keep
the default settings. With a configuration other than `FedAvg`, give the same `--config` to the server and to the
clients.

`./start_clients.sh 10` opens every client in its own xterm window. `centralized.py` trains the same model on the
data of all the clients together, for as many epochs as each of them; `--rounds` changes the length.

## Data

The dataset is the digits part of [Federated EMNIST](https://www.tensorflow.org/federated/tutorials/federated_learning_for_image_classification),
28×28 images grouped by writer.

- If the TensorFlow Federated cache `~/.tff/emnist_all.sqlite` exists, it is read directly (TensorFlow Federated is
  not needed).
- Otherwise the standard MNIST is downloaded and split at random among the clients, which makes them all similar. Over
  TCP, give every client the number of clients of the server with `--clients`.

`EMNIST_SQLITE=<path>` selects another cache file, `EMNIST_SOURCE=keras` forces the standard MNIST.
