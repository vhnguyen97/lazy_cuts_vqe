"""Absolute performance of each method across configurations.

    python compare_configs.py "default:conf2_atsp_n8,conf2_tw_n8" \
        "CVaR:sens_cvar_atsp,sens_cvar_atsptw" [--methods rand+qaoa rand+stoch]

The first configuration is the reference. For every method and every other
configuration, on the instances present in all configurations: instances
solved, median samples to the optimum (runs that reached it), and the
geometric-mean ratio configuration / reference of the samples to the optimum,
paired by instance, with a 95% percentile-bootstrap interval (a run that
never reaches the optimum is counted at its whole budget).
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from sensitivity import boot_ratio, load_runs, samples


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help='"label:folder[,folder...]"')
    ap.add_argument("--methods", nargs="+", default=["rand+qaoa", "rand+stoch"])
    a = ap.parse_args()

    cfgs = []
    for spec in a.configs:
        label, folders = spec.split(":", 1)
        runs = {}
        for f in folders.split(","):
            runs.update(load_runs(f))
        cfgs.append((label, runs))

    print(f"Reference: {cfgs[0][0]}\n")
    print("| Method | Configuration | Instances | Solved | Median samples to opt. | "
          "Ratio to reference [95% CI] |")
    print("|---|---|---|---|---|---|")
    for m in a.methods:
        common = None
        for _, runs in cfgs:
            ks = {k for (k, mm) in runs if mm == m}
            common = ks if common is None else common & ks
        keys = sorted(common)
        ref = cfgs[0][1]
        for label, runs in cfgs:
            solved = sum(runs[(k, m)]["optimal"] == "True" for k in keys)
            reached = [samples(runs[(k, m)]) for k in keys
                       if runs[(k, m)]["optimal"] == "True"]
            med = f"{np.median(reached):.0f}" if reached else "--"
            if label == cfgs[0][0]:
                ratio = "1 (reference)"
            else:
                logs = [math.log(max(samples(runs[(k, m)]), 1) / max(samples(ref[(k, m)]), 1))
                        for k in keys]
                r, lo, hi = boot_ratio(logs)
                ratio = f"{r:.2f} [{lo:.2f}, {hi:.2f}]"
            print(f"| {m} | {label} | {len(keys)} | {solved} | {med} | {ratio} |")


if __name__ == "__main__":
    main()
