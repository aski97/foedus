"""
Storage layout for the results of the runs.

    <results_dir>/
        benchmarks/                       # tracked by git: reference results to beat
            FedAvg_64r_10c/
                config.json               # how the result was produced + summary
                accuracy.npy  loss.npy    # global model, mean over clients, one value per round (0 = initial model)
                confusion_matrix.npy      # mean confusion matrix of the last round
                model.json                # description of the trained model
                clients/accuracy.npy      # shape (n_clients, n_rounds + 1)
                clients/loss.npy
                clients/training_time_s.npy  ...  # costs (ROUND_COSTS), shape (n_clients, n_rounds)
                training_time_s.npy  ...  # only centralized runs: costs of the whole run, one value per round
                plots/*.png               # (optional)
        runs/                             # ignored by git: one folder per execution
            2026-12-08_221530_a3f9c1_FedAvg_2r_3c/ ...

A run becomes a benchmark with ``promote_run`` (or ``foedus-results promote``).
"""
import datetime as _dt
import json
import logging
import os
import platform
import secrets
import shutil
import subprocess

import numpy as np

from ..costs import ROUND_COSTS, TIME_COSTS, total_cost
from .completed_run import ClientResult, CompletedRun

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
    """Name and parameters of an aggregation algorithm, as saved in config.json."""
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

def save_run(run: CompletedRun, results_dir: str, tag: str | None = None) -> str:
    """
    Write the results of a run in a new folder of <results_dir>/runs.
    :param tag: suffix of the folder name
    :return: the folder
    """
    results_dir = os.path.abspath(results_dir)
    created_at = _dt.datetime.now()
    run_config = run.run_config or {}
    name = run_config.get("name", run.algorithm["name"])
    if run_config.get("validation_fold") is not None:
        name += f"_val{run_config['validation_fold']}"
    # distinguishes runs that end in the same second; not from `random`, which the seed of the run makes predictable
    run_id = secrets.token_hex(3)
    folder = f"{created_at:%Y-%m-%d_%H%M%S}_{run_id}_{result_name(name, run.number_rounds, run.number_clients, tag)}"
    path = os.path.join(results_dir, RUNS, folder)
    os.makedirs(os.path.join(path, "clients"))

    accuracy, loss = run.accuracy, run.loss
    np.save(os.path.join(path, "accuracy.npy"), accuracy)
    np.save(os.path.join(path, "loss.npy"), loss)
    np.save(os.path.join(path, "clients", "accuracy.npy"), run.clients_accuracy)
    np.save(os.path.join(path, "clients", "loss.npy"), run.clients_loss)
    for name, costs in run.costs.items():
        np.save(os.path.join(path, f"{name}.npy"), costs)
    for name in ROUND_COSTS:
        if (costs := run.clients_cost(name)) is not None:
            np.save(os.path.join(path, "clients", f"{name}.npy"), costs)
    np.save(os.path.join(path, "confusion_matrix.npy"), run.confusion_matrix)

    config = {
        "name": folder,
        "created_at": created_at.isoformat(timespec="seconds"),
        "run_config": _jsonable(run.run_config),
        "algorithm": run.algorithm,
        "number_clients": run.number_clients,
        "number_rounds": run.number_rounds,
        "transport": run.transport,
        "clients": {str(client_id): _describe_client(client) for client_id, client in run.clients.items()},
        "metadata": _jsonable(run.metadata),
        "summary": summarize(accuracy, loss),
        "timing": _jsonable(run.timing),
        "versions": _versions(),
        "git": _git_info(results_dir),
    }
    if costs := _total_costs(run):
        config["costs"] = costs
    with open(os.path.join(path, CONFIG), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(path, MODEL), "w") as f:
        json.dump(run.architecture, f, indent=2)
    logger.info("Results saved in %s", path)
    return path


def _total_costs(source: ClientResult | CompletedRun) -> dict:
    """Total times and peak memory of a client or of a run, without those that were not measured."""
    costs = {name: total_cost(source.costs[name]) for name in TIME_COSTS if name in source.costs}
    costs["peak_memory_mb"] = source.peak_memory_mb
    return {name: round(value, 3) for name, value in costs.items() if value is not None}


def _describe_client(client: ClientResult) -> dict:
    """Settings and total costs of a client."""
    sizes = {"bytes_to_client": client.bytes_to_client, "bytes_from_client": client.bytes_from_client,
             "training_data_bytes": client.training_data_bytes}
    return _jsonable({**client.settings, **_total_costs(client),
                      **{key: value for key, value in sizes.items() if value is not None}})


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
        "costs": {name: opt(f"{name}.npy") for name in ROUND_COSTS},
        "clients_costs": {name: opt("clients", f"{name}.npy") for name in ROUND_COSTS},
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
    """Copy a run into <results_dir>/benchmarks/<name> (default: name without the timestamp and the id)."""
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
