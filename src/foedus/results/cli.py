"""
foedus-results: inspect, compare and plot the results of an experiment.

    foedus-results compare <experiment>                      # benchmarks + runs table
    foedus-results compare <experiment> --run latest         # last run vs comparable benchmarks: same rounds and
                                                             # clients, or centralized with the same clients
    foedus-results compare <experiment> --run <run> --all    # vs every benchmark
    foedus-results promote <experiment> latest [--name FedAvg_64r_10c_lr0.002]
    foedus-results plot <experiment> [--runs] [--save DIR]   # mean accuracy/loss curves, grouped by rounds
    foedus-results show <result> [--rounds 8 24] [--clients] # metrics of a benchmark/run at given rounds
    foedus-results combine <first_run> <second_run> <output>

<experiment> is an experiment folder (e.g. experiments/emnist) or its results/ folder; <run> is a run folder,
a folder name in runs/, or 'latest'.
"""
import argparse
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np

from .store import (BENCHMARKS, CENTRALIZED, MODEL, RUNS, TEST_DATA, evaluated_on, list_results, load_result,
                    promote_run, summarize)


def find_results_dir(path: str) -> str:
    path = os.path.abspath(path)
    if os.path.basename(path) != "results" and os.path.isdir(os.path.join(path, "results")):
        path = os.path.join(path, "results")
    return path


def resolve_run(results_dir: str, run: str) -> str:
    if run == "latest":
        runs_dir = os.path.join(results_dir, RUNS)
        runs = sorted(d for d in os.listdir(runs_dir) if not d.startswith("legacy_")) if os.path.isdir(runs_dir) else []
        if not runs:
            sys.exit("No runs found")
        return os.path.join(runs_dir, runs[-1])
    if os.path.isdir(run):
        return os.path.abspath(run)
    candidate = os.path.join(results_dir, RUNS, run)
    if os.path.isdir(candidate):
        return candidate
    sys.exit(f"Run not found: {run}")


def shape_of(result: dict) -> tuple:
    cfg = result["config"]
    return cfg.get("number_rounds"), cfg.get("number_clients")


def fmt_time(result: dict) -> str:
    """Total wall-clock time of the run, if recorded (legacy results have none)."""
    total = (result["config"].get("timing") or {}).get("total_s")
    if total is None:
        return "n/a"
    m, sec = divmod(int(round(total)), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{sec:02d}s"


def print_table(title: str, results: list[dict]) -> None:
    print(f"\n{title}")
    if not results:
        print("  (none)")
        return
    header = (f"  {'name':44s} {'rounds':>6s} {'clients':>7s} {'final acc':>9s} {'best acc':>8s} {'@round':>6s} "
              f"{'final loss':>10s} {'time':>8s}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in sorted(results, key=lambda r: -r["summary"].get("final_accuracy", 0)):
        s, (rounds, clients) = r["summary"], shape_of(r)
        print(f"  {r['name']:44s} {rounds!s:>6s} {clients!s:>7s} {s['final_accuracy']:9.4f} "
              f"{s['best_accuracy']:8.4f} {s['best_accuracy_round']:6d} {s['final_loss']:10.4f} {fmt_time(r):>8s}")


def compare(run: dict, benchmarks: list[dict], use_all: bool) -> None:
    rounds, clients = shape_of(run)

    def is_comparable(benchmark: dict) -> bool:
        # the centralized baseline is a reference for the runs of any length
        is_baseline = (benchmark["config"].get("algorithm") or {}).get("name") == CENTRALIZED
        return shape_of(benchmark) == (rounds, clients) or (is_baseline and shape_of(benchmark)[1] == clients)

    pool = [b for b in benchmarks if use_all or is_comparable(b)]
    print(f"\nRun: {run['name']}  ({rounds} rounds, {clients} clients)")
    s = run["summary"]
    print(f"  final accuracy {s['final_accuracy']:.4f}  best {s['best_accuracy']:.4f} @ round {s['best_accuracy_round']}"
          f"  final loss {s['final_loss']:.4f}  time {fmt_time(run)}")
    if evaluated_on(run["config"]) != {TEST_DATA}:
        print("  Evaluated on validation data: it cannot be compared with the benchmarks, which use the test data.")
        return
    if not pool:
        print("  No benchmark with the same rounds/clients (use --all to compare with every benchmark).")
        return
    print()
    for b in sorted(pool, key=lambda b: -b["summary"]["final_accuracy"]):
        d_acc = s["final_accuracy"] - b["summary"]["final_accuracy"]
        d_loss = s["final_loss"] - b["summary"]["final_loss"]
        verdict = "BEATS" if d_acc > 0 else "below"
        print(f"  vs {b['name']:40s} acc {d_acc:+.4f}  loss {d_loss:+.4f}  -> {verdict}")


def plot(results_dir: str, include_runs: bool = False, save_dir: str | None = None) -> None:
    import matplotlib.pyplot as plt

    results = list_results(results_dir, BENCHMARKS)
    if include_runs:
        results += list_results(results_dir, RUNS)

    # group by number of rounds: only curves with the same length are compared
    groups = defaultdict(list)
    for r in results:
        if r["accuracy"] is not None:
            groups[len(r["accuracy"]) - 1].append(r)

    for rounds, group in sorted(groups.items()):
        for metric in ("accuracy", "loss"):
            fig, ax = plt.subplots()
            ax.set_title(f"Average {metric.capitalize()} - {rounds} rounds")
            ax.set_xlabel("Rounds")
            ax.set_ylabel(metric.capitalize())
            for r in group:
                ax.plot(r[metric], label=r["name"])
            ax.legend()
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                fig.savefig(os.path.join(save_dir, f"{metric}_{rounds}rounds.png"), dpi=120, bbox_inches="tight")
    if not save_dir:
        plt.show()


def show(result_dir: str, rounds: list[int] | None, per_client: bool) -> None:
    result = load_result(result_dir)
    print(result["name"], result["summary"])
    ids = list(result["config"].get("clients") or {})  # saved in the same order as the rows of the arrays
    for rnd in rounds or [len(result["accuracy"]) - 1]:
        print(f"Round: {rnd}, accuracy = {result['accuracy'][rnd]:.4f}, loss = {result['loss'][rnd]:.4f}")
        if not per_client:
            continue
        acc, loss = result["clients_accuracy"], result["clients_loss"]
        if acc is None or loss is None:
            print(f"  (no per-client data in {result['name']})")
            continue
        for i in range(len(acc)):
            # results saved by older versions do not have the ids
            label = f"client {ids[i]}" if len(ids) == len(acc) else f"client in position {i + 1} (id not saved)"
            print(f"  {label}, accuracy {acc[i][rnd]:.4f}, loss = {loss[i][rnd]:.4f}")


def combine(first: str, second: str, output: str) -> None:
    """
    Combine two runs where the second one was resumed from the final weights of the first
    (FederatedServer.load_initial_weights). Round 0 of the second run (re-evaluation of the same model) is dropped,
    so N + M rounds give N + M + 1 points.
    """
    a, b = load_result(first), load_result(second)
    if evaluated_on(a["config"]) != evaluated_on(b["config"]):
        raise ValueError(f"'{first}' and '{second}' were not evaluated on the same data (test or validation)")
    os.makedirs(os.path.join(output, "clients"), exist_ok=True)
    for key, rel in [("accuracy", "accuracy.npy"), ("loss", "loss.npy")]:
        np.save(os.path.join(output, rel), np.concatenate([a[key], b[key][1:]]))
    for key, rel in [("clients_accuracy", "clients/accuracy.npy"), ("clients_loss", "clients/loss.npy")]:
        if a[key] is not None and b[key] is not None:
            np.save(os.path.join(output, rel), np.concatenate([a[key], b[key][:, 1:]], axis=1))
    for name, costs in a["clients_costs"].items():  # no initial model here: one value for each round
        if costs is not None and b["clients_costs"][name] is not None:
            np.save(os.path.join(output, "clients", f"{name}.npy"),
                    np.concatenate([costs, b["clients_costs"][name]], axis=1))

    if os.path.isfile(os.path.join(second, MODEL)):
        shutil.copy(os.path.join(second, MODEL), output)
    cfg = dict(b["config"])
    rounds = (a["config"].get("number_rounds") or len(a["accuracy"]) - 1) + \
             (b["config"].get("number_rounds") or len(b["accuracy"]) - 1)
    acc = np.load(os.path.join(output, "accuracy.npy"))
    loss = np.load(os.path.join(output, "loss.npy"))
    cfg.update(name=os.path.basename(os.path.normpath(output)), number_rounds=rounds,
               summary=summarize(acc, loss), combined_from=[a["name"], b["name"]])
    with open(os.path.join(output, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Combined {a['name']} + {b['name']} -> {output} ({rounds} rounds)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="foedus-results", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("compare", help="Table of benchmarks and runs, or one run vs the benchmarks")
    p.add_argument("experiment", help="Experiment folder (e.g. experiments/emnist) or its results/ folder")
    p.add_argument("--run", help="Run to compare: folder, folder name in runs/, or 'latest'")
    p.add_argument("--all", action="store_true", help="Compare with all the benchmarks, not only the comparable ones")

    p = commands.add_parser("promote", help="Copy a run into benchmarks/")
    p.add_argument("experiment")
    p.add_argument("run", help="Run folder, folder name in runs/, or 'latest'")
    p.add_argument("--name", help="Benchmark name (default <configuration>_<rounds>r_<clients>c)")

    p = commands.add_parser("plot", help="Mean accuracy/loss curves of the benchmarks, grouped by rounds")
    p.add_argument("experiment")
    p.add_argument("--runs", action="store_true", help="Also plot the runs in results/runs/")
    p.add_argument("--save", metavar="DIR", help="Save PNGs to DIR instead of showing them")

    p = commands.add_parser("show", help="Metrics of a benchmark/run at given rounds")
    p.add_argument("result", help="Folder of a benchmark or run")
    p.add_argument("--rounds", type=int, nargs="+", help="Rounds to print (default: last)")
    p.add_argument("--clients", action="store_true", help="Also print the values of every client")

    p = commands.add_parser("combine", help="Join a run and its continuation (resumed from its final weights)")
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("output")

    args = parser.parse_args(argv)
    match args.command:
        case "compare":
            results_dir = find_results_dir(args.experiment)
            benchmarks = list_results(results_dir, BENCHMARKS)
            if args.run:
                compare(load_result(resolve_run(results_dir, args.run)), benchmarks, args.all)
            else:
                print_table(f"Benchmarks ({os.path.join(results_dir, BENCHMARKS)})", benchmarks)
                print_table(f"Runs ({os.path.join(results_dir, RUNS)})", list_results(results_dir, RUNS))
        case "promote":
            results_dir = find_results_dir(args.experiment)
            print(f"Promoted to {promote_run(resolve_run(results_dir, args.run), args.name)}")
        case "plot":
            plot(find_results_dir(args.experiment), args.runs, args.save)
        case "show":
            show(args.result, args.rounds, args.clients)
        case "combine":
            combine(args.first, args.second, args.output)


if __name__ == "__main__":
    main()
