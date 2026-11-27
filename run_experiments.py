"""Experiment driver for the lazy-cut cutting-plane loop on random ATSP instances.

Examples (protocol of Section 6 of the draft):

    python run_experiments.py --ns 5 6 7 8 --seed 7 --trials 10 \
        --methods lp+vqe rand+vqe lp+stoch rand+stoch lp+bvn exact uniform \
        --layers 1 --shots 1000 --restarts 3 --maxiter 120 --ensemble-size 4 \
        --max-rounds 30 --stop theorem --R 5 --out results

    # hard benchmark: 30 instances per size where the exact-oracle loop
    # does not close the (rounded) LP bound; hybrid sampler with exploration
    python run_experiments.py --ns 6 7 8 --instances hard --trials 30 \
        --methods lp+vqe mix+vqe mix+stoch rand+vqe uniform exact \
        --mix-frac 0.5 --explore 0.02 --no-certify --stop calibrated \
        --delta-ref 0.05 --epsilon 0.05 --max-rounds 60 --out results_hard

Outputs in --out:
    instances.csv  selected instances (seed, optimum, exact-loop bound, hard flag)
    runs.csv     one row per (instance, method)
    rounds.csv   one row per round, with delta_t and the other diagnostics
    summary.md   aggregate table
    summary.tex  same table in LaTeX (booktabs)
    config.json  the command-line configuration and software versions

runs.csv and rounds.csv are written run by run. If the program is interrupted
(Ctrl-C, crash, reboot), rerunning the same command resumes: completed runs
are skipped and the saved instance list is reused. --fresh starts over;
--summary-only rebuilds the tables from the CSV files.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import signal
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy

import lazy_cut_vqe
from lazy_cut_vqe import Config, make_problem, parse_method, run

DRIVER_VERSION = "2026-10-27"


def _pargs(pspec, n, seed):
    """Arguments of make_problem from a problem spec (kind, tw_width[, bins])."""
    kind, width = pspec[0], pspec[1]
    bins = pspec[2] if len(pspec) > 2 else 3
    return kind, n, seed, width, bins


def classify_instance(n: int, inst_seed: int, pspec=("atsp", 0.0)) -> dict:
    """Run the exact-oracle loop; an instance is hard if its final LP bound
    (rounded up for integer costs) stays below the optimum."""
    space, problem = make_problem(*_pargs(pspec, n, inst_seed))
    r = run(space, Config(method="exact", certify=False, stop="theorem",
                          max_rounds=100_000), 0, problem).summary
    return dict(n=n, instance_seed=inst_seed, z_opt=r["z_opt"],
                exact_rounds=r["rounds"], exact_cuts=r["n_cuts"],
                exact_path_cuts=r["n_path_cuts"],
                exact_final_bound=r["final_bound"], hard=not r["certified"],
                **problem.describe())


def select_instances(ns, seed0, trials, mode, scan_limit, pspec=("atsp", 0.0)):
    chosen = []
    for n in ns:
        if mode == "all":
            chosen += [classify_instance(n, seed0 + k, pspec) for k in range(trials)]
            continue
        found, seed = 0, seed0
        while found < trials and seed < seed0 + scan_limit:
            info = classify_instance(n, seed, pspec)
            if info["hard"]:
                chosen.append(info)
                found += 1
            seed += 1
        print(f"n={n}: {found} hard instances in seeds {seed0}..{seed - 1}",
              flush=True)
    return chosen

_SPACES: dict = {}


def _job(n, inst_seed, method, cfg_kwargs, run_seed, pspec=("atsp", 0.0)):
    key = (n, inst_seed, tuple(pspec))
    if key not in _SPACES:                       # cache per worker process
        _SPACES.clear()
        _SPACES[key] = make_problem(*_pargs(pspec, n, inst_seed))
    cfg = Config(method=method, **cfg_kwargs)
    space, problem = _SPACES[key]
    try:
        res = run(space, cfg, run_seed, problem)
    except Exception:                # one failing run must not stop a campaign
        import traceback
        return dict(error=traceback.format_exc(), n=n, instance_seed=inst_seed,
                    method=method, run_seed=run_seed), None
    res.summary.update(instance_seed=inst_seed)
    for r in res.rounds:
        r.update(n=n, instance_seed=inst_seed, method=method)
    return res.summary, res.rounds


def _fmt(x, pct=False, digits=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{100 * x:.1f}%" if pct else f"{x:.{digits}f}"


def summarize(runs):
    groups = {}
    for r in runs:
        groups.setdefault((r["n"], r["method"]), []).append(r)
    rows = []
    for (n, method), rs in sorted(groups.items()):
        gaps = [r["gap"] for r in rs if r["found_tour"]]
        deltas = [r["min_delta_nonopt"] for r in rs
                  if not math.isnan(r["min_delta_nonopt"])]
        theorem_stops = [r for r in rs if r["stop"] in ("theorem_R", "calibrated_R")]
        reached = [r for r in rs if not math.isnan(r["first_opt_round"])]
        mean_or_nan = lambda key: (statistics.mean(r[key] for r in reached)
                                   if reached else math.nan)
        rows.append(dict(
            n=n, method=method, runs=len(rs),
            tours=sum(r["found_tour"] for r in rs),
            optima=sum(r["optimal"] for r in rs),
            certified=sum(r["certified"] for r in rs),
            mean_gap=statistics.mean(gaps) if gaps else math.nan,
            mean_rounds=statistics.mean(r["rounds"] for r in rs),
            mean_cuts=statistics.mean(r["n_cuts"] for r in rs),
            theorem_stops=len(theorem_stops),
            theorem_errors=sum(not r["optimal"] for r in theorem_stops),
            median_min_delta=statistics.median(deltas) if deltas else math.nan,
            collapsed_runs=sum(1 for r in rs if not math.isnan(r["frac_collapsed"])
                               and r["frac_collapsed"] > 0),
            mean_seconds=statistics.mean(r["seconds"] for r in rs),
            opt_round=mean_or_nan("first_opt_round"),
            opt_samples=mean_or_nan("samples_at_opt"),
            opt_cuts=mean_or_nan("cuts_at_opt")))
    return rows


def write_tables(rows, out):
    head = ["n", "Method", "Tours", "Optima", "Certified", "Mean gap",
            "Rounds to opt.", "Samples to opt.", "Cuts at opt.",
            "Mean rounds", "Mean cuts", "Err./R-stops", "Med. min delta",
            "Collapsed", "Time (s)"]

    def cells(r):
        k = r["runs"]
        return [str(r["n"]), r["method"], f"{r['tours']}/{k}",
                f"{r['optima']}/{k}", f"{r['certified']}/{k}",
                _fmt(r["mean_gap"], pct=True),
                _fmt(r["opt_round"], digits=1), _fmt(r["opt_samples"], digits=0),
                _fmt(r["opt_cuts"], digits=1), _fmt(r["mean_rounds"]),
                _fmt(r["mean_cuts"], digits=1),
                f"{r['theorem_errors']}/{r['theorem_stops']}",
                _fmt(r["median_min_delta"], digits=3),
                f"{r['collapsed_runs']}/{k}",
                _fmt(r["mean_seconds"], digits=1)]

    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("| " + " | ".join(head) + " |\n")
        f.write("|" + "---|" * len(head) + "\n")
        for r in rows:
            f.write("| " + " | ".join(cells(r)) + " |\n")

    with open(os.path.join(out, "summary.tex"), "w") as f:
        f.write("\\begin{tabular}{r l " + "r " * (len(head) - 2) + "}\n\\toprule\n")
        f.write(" & ".join(head).replace("delta", "$\\delta$") + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(c.replace("%", "\\%") for c in cells(r)) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


# Arguments that change results; a resumed run must use the same values.
RESULT_ARGS = ("ns", "seed", "trials", "instances", "scan_limit", "layers", "shots",
               "restarts", "maxiter", "ensemble_size", "max_rounds", "stop", "R",
               "delta_ref", "epsilon", "mix_frac", "no_certify", "penalty",
               "no_warm_params", "explore", "dynamic_N", "problem", "tw_width",
               "objective_cut", "inc_frac", "gap_bins", "objective", "cvar_alpha")


def parse_value(v):
    """Convert a CSV string back to bool / int / float when possible."""
    if v in ("True", "False"):
        return v == "True"
    for conv in (int, float):
        try:
            return conv(v)
        except ValueError:
            pass
    return v


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return [{k: parse_value(v) for k, v in r.items()} for r in csv.DictReader(f)]


class IncrementalCSV:
    """Append rows to a CSV file as soon as they are produced (flushed to disk)."""

    def __init__(self, path):
        self.path = path
        self.fields = None
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, newline="") as f:
                self.fields = next(csv.reader(f))

    def append(self, rows):
        if not rows:
            return
        if self.fields is None:
            self.fields = list(rows[0].keys())
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(self.fields)
        missing = set(rows[0]) - set(self.fields)
        if missing and not getattr(self, "_warned", False):
            # Older results folder: keep its columns so that resuming works;
            # the new columns are simply not recorded in this folder.
            print(f"warning: {os.path.basename(self.path)} predates columns "
                  f"{sorted(missing)}; they are not recorded in this folder",
                  flush=True)
            self._warned = True
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            w.writerows(rows)
            f.flush()
            os.fsync(f.fileno())


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ns", type=int, nargs="+", default=[5, 6, 7])
    ap.add_argument("--problem", choices=["atsp", "atsptw", "gap"], default="atsp",
                    help="atsp; atsptw (ATSP with time windows, depot = city 0); "
                         "gap (generalized assignment; --ns gives the number of items)")
    ap.add_argument("--gap-bins", type=int, default=3,
                    help="gap: number of bins")
    ap.add_argument("--tw-width", type=float, default=400.0,
                    help="atsptw: width parameter of the time windows (smaller = "
                         "tighter, fewer feasible tours)")
    ap.add_argument("--seed", type=int, default=7, help="first instance seed")
    ap.add_argument("--trials", type=int, default=10, help="instances per size")
    ap.add_argument("--instances", choices=["all", "hard"], default="all",
                    help="'hard': keep only instances where the exact-oracle "
                         "loop does not certify (scan seeds from --seed)")
    ap.add_argument("--scan-limit", type=int, default=2000,
                    help="max seeds scanned per size for --instances hard")
    ap.add_argument("--methods", nargs="+",
                    default=["lp+vqe", "rand+vqe", "lp+stoch", "exact"],
                    help="<init>+<sampler> with init in {lp,rand,mix,inc} and sampler in "
                         "{vqe,stoch,bvn}; or 'exact', 'uniform'")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--maxiter", type=int, default=120)
    ap.add_argument("--ensemble-size", type=int, default=4)
    ap.add_argument("--max-rounds", type=int, default=30)
    ap.add_argument("--stop", choices=["theorem", "calibrated", "nonew", "at-optimum"],
                    default="theorem",
                    help="theorem: fixed --R; calibrated: R from Theorem 1(b) "
                         "with --delta-ref (or the --explore guarantee) and --epsilon; "
                         "at-optimum: stop when the incumbent equals the known "
                         "optimum (evaluation of samplers only)")
    ap.add_argument("--dynamic-N", action="store_true",
                    help="calibrated: R = min of the static rule and of a rule "
                         "based on the remaining number of possible productive "
                         "rounds (each at eps/2)")
    ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--delta-ref", type=float, default=None)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--inc-frac", type=float, default=0.5,
                    help="init 'inc': fraction of the ensemble started at the "
                         "incumbent (the rest is random)")
    ap.add_argument("--mix-frac", type=float, default=0.5,
                    help="init 'mix': fraction of random starts in the ensemble")
    ap.add_argument("--no-certify", action="store_true",
                    help="do not stop when the incumbent meets the LP bound")
    ap.add_argument("--penalty", type=float, default=None,
                    help="SEC penalty M (default n*(cmax-cmin)+1, above Delta)")
    ap.add_argument("--no-warm-params", action="store_true")
    ap.add_argument("--objective", choices=["mean", "cvar"], default="mean",
                    help="variational objective: expected energy, or CVaR of "
                         "level --cvar-alpha")
    ap.add_argument("--cvar-alpha", type=float, default=0.1)
    ap.add_argument("--objective-cut", action="store_true",
                    help="once an incumbent of cost u exists, add the objective "
                         "cut c(x) <= u - 1 as a penalty to the sampled objective")
    ap.add_argument("--explore", type=float, default=0.0,
                    help="fraction eta of uniform sampling mixed into every shot")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--fresh", action="store_true",
                    help="delete previous results in --out instead of resuming")
    ap.add_argument("--summary-only", action="store_true",
                    help="only rebuild summary.md / summary.tex from the CSV files")
    a = ap.parse_args(argv)

    # ---- consistency checks before any work -------------------------------
    module_version = getattr(lazy_cut_vqe, "VERSION", "unknown")
    if module_version != DRIVER_VERSION:
        sys.exit(f"lazy_cut_vqe.py (version {module_version}) does not match "
                 f"run_experiments.py (version {DRIVER_VERSION}). Replace all the "
                 f"files with those of the same archive.")
    for m in a.methods:
        try:
            parse_method(m)
        except Exception as exc:
            sys.exit(f"unknown method '{m}': {exc}")

    os.makedirs(a.out, exist_ok=True)
    runs_path = os.path.join(a.out, "runs.csv")
    rounds_path = os.path.join(a.out, "rounds.csv")
    inst_path = os.path.join(a.out, "instances.csv")
    cfg_path = os.path.join(a.out, "config.json")

    if a.summary_only:
        finish(a.out, runs_path)
        return

    if a.fresh:
        for pth in (runs_path, rounds_path, inst_path, cfg_path):
            if os.path.exists(pth):
                os.remove(pth)

    # ---- resume: check that the configuration is the same ----------------
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))["args"]
        new = vars(a)
        # A key absent from an older config.json was not an option then: the
        # run used what is now its default value.
        diff = {k: (old.get(k, ap.get_default(k)), new.get(k)) for k in RESULT_ARGS
                if old.get(k, ap.get_default(k)) != new.get(k)}
        if diff:
            sys.exit(f"{a.out} holds results of a different configuration: {diff}.\n"
                     f"Use another --out, or --fresh to overwrite.")
    with open(cfg_path, "w") as f:
        json.dump(dict(args=vars(a), python=sys.version, numpy=np.__version__,
                       scipy=scipy.__version__, platform=platform.platform()),
                  f, indent=2)

    cfg_kwargs = dict(layers=a.layers, shots=a.shots, restarts=a.restarts,
                      maxiter=a.maxiter, ensemble=a.ensemble_size,
                      max_rounds=a.max_rounds, stop=a.stop, R=a.R,
                      certify=not a.no_certify, penalty=a.penalty,
                      warm_params=not a.no_warm_params,
                      explore=a.explore, delta_ref=a.delta_ref,
                      epsilon=a.epsilon, mix_frac=a.mix_frac,
                      dynamic_N=a.dynamic_N, objective_cut=a.objective_cut,
                      inc_frac=a.inc_frac, objective=a.objective,
                      cvar_alpha=a.cvar_alpha)

    # ---- instances: reuse the saved list when resuming ---------------------
    instances = read_csv(inst_path)
    if instances:
        print(f"Resuming: {len(instances)} instances read from {inst_path}")
    else:
        instances = select_instances(a.ns, a.seed, a.trials, a.instances, a.scan_limit,
                                     (a.problem, a.tw_width, a.gap_bins))
        write_csv(inst_path, instances)

    # ---- skip completed runs; drop rounds of runs that did not complete -----
    done = {(r["n"], r["instance_seed"], r["method"]) for r in read_csv(runs_path)}
    if os.path.exists(rounds_path):
        kept = [r for r in read_csv(rounds_path)
                if (r["n"], r["instance_seed"], r["method"]) in done]
        if os.path.exists(rounds_path):
            os.remove(rounds_path)
        IncrementalCSV(rounds_path).append(kept)
    jobs = [(inst["n"], inst["instance_seed"], m, cfg_kwargs,
             1000 * inst["instance_seed"] + j, (a.problem, a.tw_width, a.gap_bins))
            for inst in instances for j, m in enumerate(a.methods)
            if (inst["n"], inst["instance_seed"], m) not in done]
    print(f"{len(done)} runs already done, {len(jobs)} to go", flush=True)

    runs_out, rounds_out = IncrementalCSV(runs_path), IncrementalCSV(rounds_path)

    def _on_sigterm(signum, frame):   # e.g. a batch scheduler stopping the job
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _on_sigterm)

    errors_path = os.path.join(a.out, "errors.log")
    n_errors = [0]

    def collect(summary, rds):
        if rds is None and "error" in summary:
            n_errors[0] += 1
            msg = (f"n={summary['n']} seed={summary['instance_seed']} "
                   f"{summary['method']} run_seed={summary['run_seed']} FAILED\n"
                   f"{summary['error']}\n")
            with open(errors_path, "a") as f:
                f.write(msg)
            print(msg, flush=True)
            return
        # rounds first: a run counts as done only once its summary is written
        rounds_out.append(rds)
        runs_out.append([summary])
        print(f"n={summary['n']} seed={summary['instance_seed']} "
              f"{summary['method']:<11} opt={summary['optimal']!s:<5} "
              f"gap={_fmt(summary['gap'], pct=True):>6} rounds={summary['rounds']:>3} "
              f"cuts={summary['n_cuts']:>3} first_opt={summary['first_opt_round']} "
              f"stop={summary['stop']}", flush=True)

    try:
        if a.jobs > 1:
            # Workers ignore Ctrl-C; the main process handles it and stops them.
            ex = ProcessPoolExecutor(a.jobs, initializer=_ignore_sigint)
            try:
                futs = [ex.submit(_job, *jb) for jb in jobs]
                for fu in as_completed(futs):
                    collect(*fu.result())
            except BaseException:
                for proc in list(getattr(ex, "_processes", {}).values()):
                    proc.terminate()
                raise
            finally:
                ex.shutdown(wait=False, cancel_futures=True)
        else:
            for jb in jobs:
                collect(*_job(*jb))
    except KeyboardInterrupt:
        # Further signals (e.g. sent to the whole process group) must not
        # interrupt the writing of the summary tables.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        print("\nInterrupted: completed runs are saved; rerun the same command "
              "to resume.", flush=True)
    if n_errors[0]:
        print(f"{n_errors[0]} run(s) failed; tracebacks in {errors_path}. "
              f"Rerunning the same command retries them.", flush=True)
    finish(a.out, runs_path)


def _ignore_sigint():
    """Worker initializer: Ctrl-C is handled by the main process only, and
    SIGTERM (sent by the main process on interruption) terminates the worker."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def finish(out, runs_path):
    runs = read_csv(runs_path)
    if not runs:
        print("No completed runs yet.")
        return
    rows = summarize(runs)
    write_tables(rows, out)
    print(open(os.path.join(out, "summary.md")).read())


if __name__ == "__main__":
    main()
