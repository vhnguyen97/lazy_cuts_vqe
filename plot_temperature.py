"""Figure: Boltzmann samplers as a function of temperature, other samplers as
reference lines.

    python plot_temperature.py results_dir [output.png]

Reads runs.csv and rounds.csv of a results folder that contains methods
named boltz:<T>. For each temperature it plots
  (a) the fraction of instances solved within the budget,
  (b) the median number of cuts at the optimum (runs that reached it),
  (c) the mean improvement probability delta_t over the rounds whose
      incumbent exists and is not optimal.
Every other method found in the folder is drawn as a horizontal line, so that
it can be read as an "effective temperature".
"""
from __future__ import annotations

import csv
import math
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def per_method(d):
    runs = load(os.path.join(d, "runs.csv"))
    stats = defaultdict(dict)
    by = defaultdict(list)
    for r in runs:
        by[r["method"]].append(r)
    for m, rs in by.items():
        solved = [r for r in rs if r["optimal"] == "True"]
        stats[m]["solved"] = len(solved) / len(rs)
        cuts = [_f(r["cuts_at_opt"]) for r in solved]
        stats[m]["cuts"] = float(np.median(cuts)) if cuts else math.nan
    deltas = defaultdict(list)
    rpath = os.path.join(d, "rounds.csv")
    if os.path.exists(rpath):
        for r in load(rpath):
            if r.get("has_incumbent_before") == "True" and \
                    r["incumbent_optimal_before"] == "False":
                deltas[r["method"]].append(_f(r["delta_t"]))
    for m in stats:
        v = deltas.get(m, [])
        stats[m]["delta"] = float(np.mean(v)) if v else math.nan
    return stats


def main(d, out, refs=None):
    st = per_method(d)
    temps = sorted((float(m.split(":", 1)[1]), m) for m in st if m.startswith("boltz:"))
    if not temps:
        sys.exit("no boltz:<T> method in this folder")
    T = [t for t, _ in temps]
    others = [m for m in sorted(st) if not m.startswith("boltz:")]
    if refs:
        missing = [m for m in refs if m not in st]
        if missing:
            print(f"warning: not in this folder: {missing}")
        others = [m for m in refs if m in st]
    panels = [("solved", "Instances solved within budget"),
              ("cuts", "Median cuts at the optimum"),
              ("delta", r"Mean $\delta_t$ (non-optimal incumbent)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, (key, title) in zip(axes, panels):
        ax.plot(T, [st[m][key] for _, m in temps], "o-", color="black",
                label="Boltzmann (exact)")
        for i, m in enumerate(others):
            v = st[m][key]
            if not math.isnan(v):
                ref = m in ("exact", "uniform", "grover")
                ax.axhline(v, ls="--" if ref else "-", lw=1.2 if ref else 1.6,
                           color=colors[i % len(colors)], label=m)
        ax.set_xscale("log")
        ax.set_xlabel("temperature T")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 0.87, 1))
    fig.savefig(out, dpi=160)
    print(f"written {out}")
    print("method | solved | median cuts at opt | mean delta_t")
    for _, m in temps:
        print(f"{m} | {st[m]['solved']:.2f} | {st[m]['cuts']:.1f} | {st[m]['delta']:.3f}")
    for m in others:
        print(f"{m} | {st[m]['solved']:.2f} | {st[m]['cuts']:.1f} | {st[m]['delta']:.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("output", nargs="?", default=None)
    ap.add_argument("--refs", nargs="+", default=None,
                    help="methods drawn as horizontal lines (default: all others)")
    a = ap.parse_args()
    main(a.folder, a.output or os.path.join(a.folder, "temperature.png"), a.refs)
