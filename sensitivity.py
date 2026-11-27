"""Sensitivity of a paired comparison to the optimizer configuration.

    python sensitivity.py "default:conf2_atsp_n8,conf2_tw_n8" \
        "restarts=1:sens_r1_atsp,sens_r1_tw" "restarts=5:sens_r5_atsp,sens_r5_tw" \
        ... [--a rand+qaoa] [--b rand+stoch] [--out sensitivity]

Each argument is "label:folder[,folder...]"; the folders of one label are
pooled (for instance the ATSP and ATSP-TW halves of one configuration).
Instances are matched by (problem, n, seed) within each configuration.
For every configuration the script reports, for methods A and B: instances
solved, instances solved by only one of them (sign test), and the
geometric-mean ratios A/B of the samples to the optimum and of the cuts at
the optimum with 95% percentile-bootstrap intervals (a run that never reaches
the optimum is counted at its whole budget); and the share of stalled rounds
(sampler-alone improvement probability below 1e-3) among the rounds whose
incumbent exists and is not optimal. Writes <out>.md and <out>.png.
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load_runs(folder):
    rows = list(csv.DictReader(open(os.path.join(folder, "runs.csv"), newline="")))
    out = {}
    for r in rows:
        key = (r.get("problem", "atsp"), r["n"], r["instance_seed"])
        out[(key, r["method"])] = r
    return out


def stalled_share(folder, method):
    path = os.path.join(folder, "rounds.csv")
    if not os.path.exists(path):
        return []
    v = []
    for r in csv.DictReader(open(path, newline="")):
        if r["method"] != method or r.get("has_incumbent_before") != "True" \
                or r["incumbent_optimal_before"] != "False":
            continue
        ds = _f(r.get("delta_sampler"))
        if not math.isnan(ds):
            v.append(ds < 1e-3)
    return v


def boot_ratio(logs, n_boot=5000, seed=12345):
    v = np.asarray(logs, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    b = v[idx].mean(axis=1)
    return math.exp(v.mean()), math.exp(np.quantile(b, 0.025)), math.exp(np.quantile(b, 0.975))


def samples(r):
    v = _f(r.get("samples_at_opt"))
    return v if not math.isnan(v) else _f(r.get("total_samples"))


def cuts(r):
    v = _f(r.get("cuts_at_opt"))
    return v if not math.isnan(v) else _f(r.get("n_cuts"))


def analyze(label, folders, a, b, restrict=None):
    runs = {}
    for f in folders:
        runs.update(load_runs(f))
    keys = sorted({k for (k, m) in runs if (k, a) in runs and (k, b) in runs})
    if restrict is not None:
        keys = [k for k in keys if k in restrict]
    sa = sum(runs[(k, a)]["optimal"] == "True" for k in keys)
    sb = sum(runs[(k, b)]["optimal"] == "True" for k in keys)
    ao = sum(runs[(k, a)]["optimal"] == "True" and runs[(k, b)]["optimal"] != "True" for k in keys)
    bo = sum(runs[(k, b)]["optimal"] == "True" and runs[(k, a)]["optimal"] != "True" for k in keys)
    p = binomtest(ao, ao + bo).pvalue if ao + bo else 1.0
    ls = [math.log(max(samples(runs[(k, a)]), 1) / max(samples(runs[(k, b)]), 1)) for k in keys]
    lc = [math.log(max(cuts(runs[(k, a)]), 1) / max(cuts(runs[(k, b)]), 1)) for k in keys]
    st_a = sum((stalled_share(f, a) for f in folders), [])
    st_b = sum((stalled_share(f, b) for f in folders), [])
    return dict(label=label, n=len(keys), solved_a=sa, solved_b=sb, only_a=ao, only_b=bo,
                p=p, samples=boot_ratio(ls), cuts=boot_ratio(lc),
                stall_a=np.mean(st_a) if st_a else math.nan,
                stall_b=np.mean(st_b) if st_b else math.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help='"label:folder[,folder...]"')
    ap.add_argument("--a", default="rand+qaoa")
    ap.add_argument("--b", default="rand+stoch")
    ap.add_argument("--out", default="sensitivity")
    ap.add_argument("--all-instances", action="store_true",
                    help="use every instance of each configuration instead of "
                         "only the instances common to all configurations")
    args = ap.parse_args()

    specs = [(sp.split(":", 1)[0], sp.split(":", 1)[1].split(",")) for sp in args.configs]
    restrict = None
    if not args.all_instances:
        common = None
        for _, folders in specs:
            ks = set()
            for f in folders:
                ks |= {k for (k, m) in load_runs(f) if m in (args.a, args.b)}
            common = ks if common is None else common & ks
        restrict = common
    res = [analyze(label, folders, args.a, args.b, restrict) for label, folders in specs]

    fmt = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
    pct = lambda x: "--" if math.isnan(x) else f"{100 * x:.0f}%"
    lines = [f"# Sensitivity of {args.a} vs {args.b}", "",
             f"| Configuration | Instances | Solved {args.a} / {args.b} | Only one (p) | "
             f"Samples to opt., A/B | Cuts at opt., A/B | Stalled rounds A / B |",
             "|---|---|---|---|---|---|---|"]
    for r in res:
        lines.append(f"| {r['label']} | {r['n']} | {r['solved_a']} / {r['solved_b']} | "
                     f"{r['only_a']} / {r['only_b']} ({r['p']:.3f}) | {fmt(r['samples'])} | "
                     f"{fmt(r['cuts'])} | {pct(r['stall_a'])} / {pct(r['stall_b'])} |")
    lines += ["", "Ratios below one: A needs fewer samples or cuts than B. A run that "
              "never reaches the optimum is counted at its whole budget."]
    text = "\n".join(lines)
    open(args.out + ".md", "w").write(text + "\n")
    print(text)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(res))[::-1]
    for off, key, name in ((0.12, "samples", "samples to optimum"),
                           (-0.12, "cuts", "cuts at optimum")):
        v = np.array([r[key][0] for r in res])
        lo = np.array([r[key][1] for r in res])
        hi = np.array([r[key][2] for r in res])
        ax.errorbar(v, y + off, xerr=[v - lo, hi - v], fmt="o", capsize=3, label=name)
    ax.axvline(1.0, color="grey", lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in res])
    ax.set_xlabel(f"geometric-mean ratio {args.a} / {args.b} (95% interval)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=160)
    print(f"written {args.out}.md and {args.out}.png")


if __name__ == "__main__":
    main()
