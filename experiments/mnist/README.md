# MNIST

Ten clients learn to recognize handwritten digits. Each client has the digits of a single writer, so the data differs
from client to client, as in a real federation.

## Run

From this folder:

```bash
uv run python server.py --inprocess [--clients 10] [--rounds 8] [--algo FedAvg] [--tag TAG]
```

Over TCP, start the server and then one client per id (0, 1, 2, ...):

```bash
uv run python server.py --clients 3 --rounds 2 &
for i in 0 1 2; do uv run python client.py $i --epochs 2 & done; wait
```

This is a quick check of the connection: two rounds of two epochs are not enough to learn. For a real training keep
the default settings.

`./start_clients.sh 10` opens every client in its own xterm window. `centralized_learning/train.py` trains the same
model on the data of all the clients together.

## Data

The dataset is the digits part of [Federated EMNIST](https://www.tensorflow.org/federated/tutorials/federated_learning_for_image_classification),
28×28 images grouped by writer.

- If the TensorFlow Federated cache `~/.tff/emnist_all.sqlite` exists, it is read directly (TensorFlow Federated is
  not needed).
- Otherwise the standard MNIST is downloaded and split at random among the clients, which makes them all similar. Over
  TCP, give every client the number of clients of the server with `--num-clients`.

`EMNIST_SQLITE=<path>` selects another cache file, `EMNIST_SOURCE=keras` forces the standard MNIST.
