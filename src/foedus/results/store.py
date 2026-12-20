"""
Storage layout for the results of the runs.

    <results_dir>/
        benchmarks/                       # tracked by git: reference results to beat
            FedAvg_64r_10c/
                config.json               # how the result was produced + summary
                accuracy.npy  loss.npy    # federated model, mean over clients, one value per round (round 0 = initial model)
                confusion_matrix.npy      # mean confusion matrix of the last round (if available)
                model.json                # description of the trained model
                clients/accuracy.npy      # shape (n_clients, n_rounds + 1)
                clients/loss.npy
                plots/*.png               # (optional)
        runs/                             # ignored by git: one folder per execution
            2026-12-08_221530_FedAvg_2r_3c/ ...

A run becomes a benchmark with ``promote_run`` (or ``foedus-results promote``).
"""
import datetime as _dt
import json
import logging
import os
import platform
import shutil
import subprocess

import numpy as np

from ..messages import client_sort_key

logger = logging.getLogger(__name__)

BENCHMARKS = "benchmarks"
RUNS = "runs"
CENTRALIZED = "Centralized"  # algorithm name of the centralized runs
TEST_DATA = "test data"  # what the runs are evaluated on, unless they have a validation fold
CONFIG = "config.json"
MODEL = "model.json"


# --------------------------------------------------------------------------- helpers

def result_name(name: str, rounds: int, clients: int, tag: str | None = None) -> str:
    """:param name: name of the configuration, or of the algorithm for the runs without one"""
    return f"{name}_{rounds}r_{clients}c" + (f"_{tag}" if tag else "")


def evaluated_on(config: dict) -> set[str]:
    """
    Data that gave the accuracy of a run, from its config.json. Only a run evaluated on {TEST_DATA} can be compared with
    a benchmark. The clients count too: over TCP they may have a configuration different from the one of the server.
    """
    sources = [config.get("run_config") or {}, *(config.get("clients") or {}).values()]
    return {source["evaluated_on"] for source in sources if "evaluated_on" in source} or {TEST_DATA}


def summarize(accuracy, loss) -> dict:
    """Headline numbers used to compare results (accuracy/loss indexed by round, round 0 = initial model)."""
    acc = np.asarray(accuracy, dtype=float)
    los = np.asarray(loss, dtype=float)
    best = int(np.argmax(acc))
    return {
        "final_accuracy": round(float(acc[-1]), 6),
        "final_loss": round(float(los[-1]), 6),
        "best_accuracy": round(float(acc[best]), 6),
        "best_accuracy_round": best,
        "min_loss": round(float(los.min()), 6),
        "min_loss_round": int(np.argmin(los)),
    }


def _jsonable(value):
    """Best-effort conversion of hyper-parameters to JSON (drops arrays / internal state)."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)) and all(isinstance(v, (bool, int, float, str)) for v in value):
        return list(value)
    if isinstance(value, dict):
        out = {str(k): _jsonable(v) for k, v in value.items()}
        return {k: v for k, v in out.items() if v is not _SKIP}
    return _SKIP


_SKIP = object()


def describe_algorithm(algorithm) -> dict:
    """Name and parameters of an aggregation algorithm, as RunStore saves them."""
    params = {}
    for key, value in vars(algorithm).items():
        if key.startswith("_"):
            continue
        conv = _jsonable(value)
        if conv is not _SKIP:
            params[key] = conv
    return {"name": type(algorithm).__name__, "params": params}


def _git_info(path: str) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=path, capture_output=True,
                                text=True, timeout=5, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=path,
                                    capture_output=True, text=True, timeout=5).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {}


def _versions() -> dict:
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("tensorflow", "keras"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    return versions


# --------------------------------------------------------------------------- writing

class RunStore:
    """Creates the folder of a new run and writes its results."""

    def __init__(self, results_dir: str, algorithm: dict, number_clients: int, number_rounds: int,
                 tag: str | None = None, metadata: dict | None = None, run_config: dict | None = None,
                 architecture: dict | None = None):
        """
        :param algorithm: {'name': ..., 'params': ...} (describe_algorithm)
        :param run_config: the RunConfig of the run as plain values ('name' included), if it was created from one
        :param architecture: description of the model (describe_model)
        """
        self.results_dir = os.path.abspath(results_dir)
        self.algorithm = algorithm
        self.number_clients = number_clients
        self.number_rounds = number_rounds
        self.metadata = dict(metadata or {})
        self.run_config = run_config
        self.architecture = architecture
        self.created_at = _dt.datetime.now()
        name = run_config["name"] if run_config else algorithm["name"]
        fold = (run_config or {}).get("validation_fold")
        if fold is not None:
            name += f"_val{fold}"
        stamp = self.created_at.strftime("%Y-%m-%d_%H%M%S")
        self.path = os.path.join(self.results_dir, RUNS,
                                 f"{stamp}_{result_name(name, number_rounds, number_clients, tag)}")
        os.makedirs(self.plots_dir, exist_ok=True)
        os.makedirs(os.path.join(self.path, "clients"), exist_ok=True)

    @property
    def plots_dir(self) -> str:
        return os.path.join(self.path, "plots")

    def save(self, processed_data: dict, clients_evaluations: dict, settings: dict, timing: dict | None = None,
             transport: str | None = None, traffic: dict | None = None) -> str:
        """
        :param clients_evaluations: {client_id: ClientReport}
        :param settings: {client_id: how the client trains (ClientUpdate.settings)}
        :param transport: name of the transport that connected the clients (e.g. 'tcp', 'in_process')
        :param traffic: {client_id: {'bytes_sent': ..., 'bytes_received': ...}} payload bytes counted by the server
        """
        acc, loss = processed_data["accuracy_avg"], processed_data["loss_avg"]
        np.save(os.path.join(self.path, "accuracy.npy"), acc)
        np.save(os.path.join(self.path, "loss.npy"), loss)
        np.save(os.path.join(self.path, "clients", "accuracy.npy"), processed_data["accuracy_per_client"])
        np.save(os.path.join(self.path, "clients", "loss.npy"), processed_data["loss_per_client"])
        if processed_data.get("cm_mean") is not None:
            np.save(os.path.join(self.path, "confusion_matrix.npy"), processed_data["cm_mean"])

        clients = {}
        for client_id, report in sorted(clients_evaluations.items(), key=lambda kv: client_sort_key(kv[0])):
            info = dict(settings.get(client_id, {}))
            info["training_execution_time_s"] = round(float(report.training_execution_time), 3)
            for key, value in (traffic or {}).get(client_id, {}).items():
                if value is not None:
                    info[key] = value
            clients[str(client_id)] = _jsonable(info)

        config = {
            "name": os.path.basename(self.path),
            "created_at": self.created_at.isoformat(timespec="seconds"),
            "run_config": _jsonable(self.run_config),
            "algorithm": self.algorithm,
            "number_clients": self.number_clients,
            "number_rounds": self.number_rounds,
            "transport": transport,
            "clients": clients,
            "metadata": _jsonable(self.metadata),
            "summary": summarize(acc, loss),
            "timing": _jsonable(timing or {}),
            "versions": _versions(),
            "git": _git_info(self.results_dir if os.path.isdir(self.results_dir) else os.getcwd()),
        }
        with open(os.path.join(self.path, CONFIG), "w") as f:
            json.dump(config, f, indent=2)
        if self.architecture is not None:
            with open(os.path.join(self.path, MODEL), "w") as f:
                json.dump(self.architecture, f, indent=2)
        logger.info("Results saved in %s", self.path)
        return self.path


# --------------------------------------------------------------------------- reading

def load_result(path: str) -> dict:
    """Load a benchmark/run folder. Missing files are returned as None."""
    def opt(*parts):
        p = os.path.join(path, *parts)
        return np.load(p, allow_pickle=True) if os.path.isfile(p) else None

    cfg_path = os.path.join(path, CONFIG)
    config = json.load(open(cfg_path)) if os.path.isfile(cfg_path) else {}
    result = {
        "path": path,
        "name": os.path.basename(os.path.normpath(path)),
        "config": config,
        "accuracy": opt("accuracy.npy"),
        "loss": opt("loss.npy"),
        "clients_accuracy": opt("clients", "accuracy.npy"),
        "clients_loss": opt("clients", "loss.npy"),
        "confusion_matrix": opt("confusion_matrix.npy"),
    }
    if result["accuracy"] is not None and result["loss"] is not None:
        result["summary"] = summarize(result["accuracy"], result["loss"])
    else:
        result["summary"] = config.get("summary", {})
    return result


def list_results(results_dir: str, kind: str = BENCHMARKS) -> list[dict]:
    base = os.path.join(results_dir, kind)
    if not os.path.isdir(base):
        return []
    return [load_result(os.path.join(base, d)) for d in sorted(os.listdir(base))
            if os.path.isdir(os.path.join(base, d))]


def promote_run(run_path: str, name: str | None = None) -> str:
    """Copy a run into <results_dir>/benchmarks/<name> (default: name without the timestamp)."""
    run_path = os.path.abspath(run_path)
    results_dir = os.path.dirname(os.path.dirname(run_path))
    cfg = load_result(run_path)["config"]
    if evaluated_on(cfg) != {TEST_DATA}:
        raise ValueError(f"'{run_path}' was evaluated on validation data: a benchmark needs the test data")
    if name is None:
        config_name = (cfg.get("run_config") or {}).get("name")
        name = result_name(config_name or cfg["algorithm"]["name"], cfg["number_rounds"], cfg["number_clients"])
    dest = os.path.join(results_dir, BENCHMARKS, name)
    if os.path.exists(dest):
        raise FileExistsError(f"Benchmark '{dest}' already exists: choose another name")
    shutil.copytree(run_path, dest)
    with open(os.path.join(dest, CONFIG)) as f:
        cfg = json.load(f)
    cfg["promoted_from"] = os.path.basename(run_path)
    cfg["name"] = name
    with open(os.path.join(dest, CONFIG), "w") as f:
        json.dump(cfg, f, indent=2)
    return dest
