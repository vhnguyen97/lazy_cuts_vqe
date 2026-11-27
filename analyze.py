"""Statistical analysis of a results directory produced by run_experiments.py.

    python analyze.py results            # writes results/analysis.md

* optima split by hard / easy instances (hard = the exact-oracle loop does not
  certify; taken from instances.csv, or from the 'exact' runs if absent);
* paired tests between methods on the same instances: exact two-sided sign
  test on "optimum found", Wilcoxon signed-rank on gaps and on SEC counts;
* delta statistics from rounds.csv, restricted to rounds that matter for
  Theorem 1 (an incumbent exists and is not optimal), with a suggested
  delta_ref for the calibrated stopping rule.
"""
from __future__ import annotations

import csv
import itertools
import math
import os
import sys
from collections import defaultdict

import warnings

import numpy as np
from scipy.stats import binomtest, wilcoxon


warnings.filterwarnings("ignore", message="Mean of empty slice")


def _b(x):
    return str(x).strip() == "True"


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def hard_set(d, runs):
    inst_path = os.path.join(d, "instances.csv")
    if os.path.exists(inst_path):
        return {(int(r["n"]), int(r["instance_seed"])) for r in load(inst_path)
                if _b(r["hard"])}, "instances.csv"
    ex = [r for r in runs if r["method"] == "exact"]
    if ex:
        return {(int(r["n"]), int(r["instance_seed"])) for r in ex
                if not _b(r["certified"])}, "exact runs (not certified)"
    return set(), "none"


def sign_test(a_only, b_only):
    m = a_only + b_only
    return 1.0 if m == 0 else binomtest(a_only, m, 0.5).pvalue


def paired_wilcoxon(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.allclose(x, y):
        return len(x), math.nan
    return len(x), float(wilcoxon(x, y, zero_method="zsplit").pvalue)


def subfactorial(n: int) -> int:
    d = [1, 0]
    for k in range(2, n + 1):
        d.append((k - 1) * (d[-1] + d[-2]))
    return d[n]


def delta_rounds(rounds, explore=0.0, shots=None):
    """Yield one record per round with a non-optimal incumbent.

    Each record has delta_t (with exploration), delta_s (sampler alone) and
    p_ground. For files written before delta_sampler existed, delta_s is
    approximated by delta_t minus the exploration floor (floored at 0).
    """
    groups = defaultdict(list)
    for r in rounds:
        groups[(r["n"], r["instance_seed"], r["method"])].append(r)
    for (n, _, m), rs in groups.items():
        rs.sort(key=lambda r: int(r["round"]))
        sh = 1 if m == "exact" else shots
        floor = (1 - (1 - explore / subfactorial(int(n))) ** sh
                 if (explore and sh and m != "exact") else 0.0)
        prev = math.inf
        for r in rs:
            if "has_incumbent_before" in r:
                has_inc = _b(r["has_incumbent_before"])
            else:  # older files: 'incumbent' is the value after the round
                has_inc = prev < math.inf
            if has_inc and not _b(r["incumbent_optimal_before"]):
                dt = _f(r["delta_t"])
                if "delta_sampler" in r and r["delta_sampler"] != "":
                    ds, exact_ds = _f(r["delta_sampler"]), True
                else:
                    ds, exact_ds = max(0.0, (dt - floor) / (1 - floor)), False
                pg = _f(r.get("p_ground_sampler") or r.get("p_ground"))
                yield dict(method=m, delta_t=dt, delta_s=ds, p_ground=pg,
                           exact=exact_ds, floor=floor,
                           key=(r["n"], r["instance_seed"]))
            prev = _f(r["incumbent"])


def backfill_time_to_optimum(d, runs):
    """Older runs.csv files lack first_opt_round / samples_at_opt / cuts_at_opt;
    recompute them from rounds.csv (the 'incumbent' column is the value after
    each round) and the shot count in config.json."""
    if runs and "first_opt_round" in runs[0]:
        return
    rpath = os.path.join(d, "rounds.csv")
    shots = None
    cpath = os.path.join(d, "config.json")
    if os.path.exists(cpath):
        import json
        shots = json.load(open(cpath))["args"].get("shots")
    first = {}
    if os.path.exists(rpath):
        for r in load(rpath):
            key = (r["n"], r["instance_seed"], r["method"])
            t = int(r["round"])
            if _f(r["incumbent"]) <= _f(r["z_opt"]) + 1e-9:
                if key not in first or t < first[key][0]:
                    first[key] = (t, int(r["n_cuts"]))
    for r in runs:
        key = (r["n"], r["instance_seed"], r["method"])
        if key in first:
            t, c = first[key]
            per = 1 if r["method"] == "exact" else shots
            r["first_opt_round"] = t + 1
            r["cuts_at_opt"] = c
            r["samples_at_opt"] = (t + 1) * per if per else math.nan
        else:
            r["first_opt_round"] = r["cuts_at_opt"] = r["samples_at_opt"] = math.nan


def bootstrap_ci(values, stat, n_boot=5000, seed=12345, level=0.95):
    """Percentile bootstrap over instances (paired values resampled jointly)."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = np.array([stat(v[i]) for i in idx])
    a = (1 - level) / 2
    return float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def effect_sizes(runs_by, methods, shots_default=None):
    """Paired effect sizes for every pair of non-exact methods.

    Per instance: success difference (A reached the optimum, minus B);
    log ratio of samples to the optimum and of cuts at the optimum, a run that
    never reaches the optimum being counted at its total budget (total samples,
    final number of cuts), which understates the difference when the better
    method is the one that succeeds. Reported as a mean difference and as
    geometric-mean ratios A/B with 95% percentile-bootstrap intervals.
    """
    def samples(r):
        v = _f(r.get("samples_at_opt"))
        if not math.isnan(v):
            return v
        t = _f(r.get("total_samples"))
        if math.isnan(t) and shots_default:
            t = _f(r.get("rounds")) * shots_default
        return t

    def cuts(r):
        v = _f(r.get("cuts_at_opt"))
        return v if not math.isnan(v) else _f(r.get("n_cuts"))

    rows = []
    meths = [m for m in methods if m != "exact"]
    for a, b in itertools.combinations(meths, 2):
        ks = [k for k in runs_by if a in runs_by[k] and b in runs_by[k]]
        if len(ks) < 2:
            continue
        succ = [float(_b(runs_by[k][a]["optimal"])) - float(_b(runs_by[k][b]["optimal"]))
                for k in ks]
        ls = [math.log(max(samples(runs_by[k][a]), 1) / max(samples(runs_by[k][b]), 1))
              for k in ks]
        lc = [math.log(max(cuts(runs_by[k][a]), 1) / max(cuts(runs_by[k][b]), 1))
              for k in ks]
        ls = [x for x in ls if not math.isnan(x)]
        lc = [x for x in lc if not math.isnan(x)]
        rows.append(dict(
            a=a, b=b, n=len(ks),
            succ=float(np.mean(succ)), succ_ci=bootstrap_ci(succ, np.mean),
            samp=math.exp(np.mean(ls)) if ls else math.nan,
            samp_ci=tuple(math.exp(x) for x in bootstrap_ci(ls, np.mean)) if ls else (math.nan,) * 2,
            cut=math.exp(np.mean(lc)) if lc else math.nan,
            cut_ci=tuple(math.exp(x) for x in bootstrap_ci(lc, np.mean)) if lc else (math.nan,) * 2))
    return rows


def censored_pairs(x, y):
    """Paired values where 'not reached' (nan) ranks worse than any value."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~(np.isnan(x) & np.isnan(y))
    x, y = x[keep], y[keep]
    big = np.nanmax(np.concatenate([x, y, [0.0]])) + 1.0
    return np.where(np.isnan(x), big, x), np.where(np.isnan(y), big, y)


def main(d):
    rpath_runs = os.path.join(d, "runs.csv")
    if not os.path.exists(rpath_runs):
        sys.exit(f"No completed run in '{d}' yet ({rpath_runs} does not exist). "
                 f"runs.csv is created when the first run finishes; check the "
                 f"progress in the log file and rerun analyze.py later.")
    runs = load(rpath_runs)
    backfill_time_to_optimum(d, runs)
    hard, src = hard_set(d, runs)
    methods = sorted({r["method"] for r in runs})
    by = defaultdict(dict)
    for r in runs:
        by[(int(r["n"]), int(r["instance_seed"]))][r["method"]] = r
    keys = sorted(by)
    out = [f"# Analysis of `{d}`", "",
           f"Hard instances: {len(hard & set(keys))} of {len(keys)} (source: {src}).", ""]

    # ---- optima, hard / easy -------------------------------------------
    out += ["## Optima found", "",
            "| Method | Hard | Easy | Total | Mean gap (tours) | Mean cuts | "
            "Rounds to opt. | Samples to opt. | Queries to opt. | Cuts at opt. |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for m in methods:
        ks = [k for k in keys if m in by[k]]
        hk = [k for k in ks if k in hard]
        ek = [k for k in ks if k not in hard]
        opt = lambda kk: sum(_b(by[k][m]["optimal"]) for k in kk)
        gaps = [_f(by[k][m]["gap"]) for k in ks if _b(by[k][m]["found_tour"])]
        cuts = [_f(by[k][m]["n_cuts"]) for k in ks]
        med = lambda key: np.nanmedian([_f(by[k][m][key]) for k in ks]) \
            if any(not math.isnan(_f(by[k][m][key])) for k in ks) else math.nan
        fm = lambda v, dg=1: "--" if math.isnan(v) else f"{v:.{dg}f}"
        has_paths = "path_cuts_at_opt" in by[ks[0]][m]
        paths = f" (paths {fm(med('path_cuts_at_opt'))})" if has_paths and \
            not math.isnan(med('path_cuts_at_opt')) and med('path_cuts_at_opt') > 0 else ""
        out.append(f"| {m} | {opt(hk)}/{len(hk)} | {opt(ek)}/{len(ek)} | "
                   f"{opt(ks)}/{len(ks)} | {100 * np.mean(gaps):.1f}% | "
                   f"{np.mean(cuts):.1f} | {fm(med('first_opt_round'))} | "
                   f"{fm(med('samples_at_opt'), 0)} | "
                   f"{fm(med('queries_at_opt'), 0) if 'queries_at_opt' in by[ks[0]][m] else '--'} | "
                   f"{fm(med('cuts_at_opt'))}{paths} |")
    out += ["", "Time-to-optimum columns are medians over runs that reached the "
            "optimum. Queries count oracle evaluations: one per sample, except "
            "for the grover sampler, where a run with k iterations costs k + 1.", ""]
    out.append("")

    # ---- paired tests -----------------------------------------------------
    for label, subset in (("all instances", keys), ("hard instances", sorted(hard & set(keys)))):
        if not subset:
            continue
        out += [f"## Paired comparisons, {label}", "",
                "Sign test on 'optimum found' (A only / B only); Wilcoxon "
                "signed-rank on gap, on final number of SECs, and on samples and "
                "SECs needed to reach the optimum (runs that never reach it rank "
                "worst).", "",
                "| A | B | A only | B only | p (sign) | p (gap) | p (cuts) | "
                "p (samples to opt.) | p (Cuts at opt.) |",
                "|---|---|---|---|---|---|---|---|---|"]
        for a, b in itertools.combinations(methods, 2):
            ks = [k for k in subset if a in by[k] and b in by[k]]
            if not ks:
                continue
            ao = sum(_b(by[k][a]["optimal"]) and not _b(by[k][b]["optimal"]) for k in ks)
            bo = sum(_b(by[k][b]["optimal"]) and not _b(by[k][a]["optimal"]) for k in ks)
            _, pg = paired_wilcoxon([_f(by[k][a]["gap"]) for k in ks],
                                    [_f(by[k][b]["gap"]) for k in ks])
            _, pc = paired_wilcoxon([_f(by[k][a]["n_cuts"]) for k in ks],
                                    [_f(by[k][b]["n_cuts"]) for k in ks])
            _, ps = paired_wilcoxon(*censored_pairs(
                [_f(by[k][a]["samples_at_opt"]) for k in ks],
                [_f(by[k][b]["samples_at_opt"]) for k in ks]))
            _, pk = paired_wilcoxon(*censored_pairs(
                [_f(by[k][a]["cuts_at_opt"]) for k in ks],
                [_f(by[k][b]["cuts_at_opt"]) for k in ks]))
            fmt = lambda p: "--" if math.isnan(p) else f"{p:.3f}"
            out.append(f"| {a} | {b} | {ao} | {bo} | {fmt(sign_test(ao, bo))} | "
                       f"{fmt(pg)} | {fmt(pc)} | {fmt(ps)} | {fmt(pk)} |")
        out += ["", "No correction for multiple comparisons is applied.", ""]

    # ---- effect sizes -----------------------------------------------------------
    shots_default = None
    cpath0 = os.path.join(d, "config.json")
    if os.path.exists(cpath0):
        import json
        shots_default = json.load(open(cpath0))["args"].get("shots")
    eff = effect_sizes(by, methods, shots_default)
    if eff:
        fmt_ci = lambda v, ci, pct=False: ("--" if math.isnan(v) else
            (f"{100 * v:+.0f} pts [{100 * ci[0]:+.0f}, {100 * ci[1]:+.0f}]" if pct
             else f"{v:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"))
        out += ["## Effect sizes (paired, 95% bootstrap intervals)", "",
                "Per pair of methods, over the instances run by both: difference in "
                "the share of instances solved (A minus B, percentage points), and "
                "geometric-mean ratios A/B of the samples needed to reach the optimum "
                "and of the cuts generated by then (below 1: A needs less). A run that "
                "never reaches the optimum is counted at its whole budget, which "
                "understates the advantage of the method that succeeds.", "",
                "| A | B | Instances | Solved, A - B | Samples to opt., A/B | Cuts at opt., A/B |",
                "|---|---|---|---|---|---|"]
        for e in eff:
            out.append(f"| {e['a']} | {e['b']} | {e['n']} | "
                       f"{fmt_ci(e['succ'], e['succ_ci'], pct=True)} | "
                       f"{fmt_ci(e['samp'], e['samp_ci'])} | {fmt_ci(e['cut'], e['cut_ci'])} |")
        out.append("")

    # ---- delta statistics ---------------------------------------------------
    rpath = os.path.join(d, "rounds.csv")
    if os.path.exists(rpath):
        explore, shots = 0.0, None
        cpath = os.path.join(d, "config.json")
        if os.path.exists(cpath):
            import json
            args = json.load(open(cpath))["args"]
            explore, shots = args.get("explore", 0.0) or 0.0, args.get("shots")
        per = defaultdict(list)
        approx = False
        for rec in delta_rounds(load(rpath), explore, shots):
            per[rec["method"]].append(rec)
            approx |= not rec["exact"]
        out += ["## Improvement probability (Theorem 1)", "",
                "Rounds where an incumbent exists and is not optimal. "
                "delta_t includes uniform exploration; delta_s is the sampler "
                "alone. A round is *collapsed* when delta_s < 1e-3: the sampler "
                "itself proposes no improving point and only exploration can.", "",
                "| Method | Rounds | mean delta_t | median delta_t | median delta_s | "
                "delta_s < 1e-3 | 1e-3 <= delta_s < 0.5 | delta_s >= 0.5 | "
                "mean p_ground (sampler) | Suggested delta_ref |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for m in methods:
            recs = per.get(m, [])
            if not recs:
                out.append(f"| {m} | 0 |" + " -- |" * 8)
                continue
            dt = np.array([r["delta_t"] for r in recs])
            ds = np.array([r["delta_s"] for r in recs])
            pg = np.array([r["p_ground"] for r in recs])
            live = dt[ds >= 1e-3]
            sug = f"{np.quantile(live, 0.1):.3f}" if len(live) else "--"
            out.append(
                f"| {m} | {len(recs)} | {np.mean(dt):.3f} | {np.median(dt):.3f} | "
                f"{np.median(ds):.3f} | "
                f"{np.mean(ds < 1e-3):.0%} | {np.mean((ds >= 1e-3) & (ds < 0.5)):.0%} | "
                f"{np.mean(ds >= 0.5):.0%} | {np.nanmean(pg):.3f} | {sug} |")
        # paired comparisons of per-instance means of delta_t and p_ground
        inst = defaultdict(lambda: defaultdict(list))
        for m, recs in per.items():
            for r in recs:
                inst[m][r["key"]].append((r["delta_t"], r["p_ground"]))
        out += ["", "### Paired comparisons of sampler diagnostics", "",
                "Per instance, mean of delta_t and of p_ground over the rounds "
                "above; Wilcoxon signed-rank on the paired means (instances where "
                "both methods have such rounds).", "",
                "| A | B | Instances | mean delta_t A / B | p | "
                "mean p_ground A / B | p |", "|---|---|---|---|---|---|---|"]
        for a, b in itertools.combinations([m for m in methods if per.get(m)], 2):
            ks = sorted(set(inst[a]) & set(inst[b]))
            if len(ks) < 2:
                continue
            da = [np.mean([x[0] for x in inst[a][k]]) for k in ks]
            db = [np.mean([x[0] for x in inst[b][k]]) for k in ks]
            ga = [np.nanmean([x[1] for x in inst[a][k]]) for k in ks]
            gb = [np.nanmean([x[1] for x in inst[b][k]]) for k in ks]
            _, pd = paired_wilcoxon(da, db)
            _, pgv = paired_wilcoxon(ga, gb)
            fmt = lambda p: "--" if math.isnan(p) else f"{p:.3f}"
            out.append(f"| {a} | {b} | {len(ks)} | {np.mean(da):.3f} / {np.mean(db):.3f} | "
                       f"{fmt(pd)} | {np.mean(ga):.3f} / {np.mean(gb):.3f} | {fmt(pgv)} |")
        out += ["", "The mean of delta_t, not its median, governs the expected number "
                "of productive rounds; with bimodal profiles the two differ widely."]
        out += ["", "A bimodal profile (many collapsed rounds and many rounds with "
                "delta_s >= 0.5) means that the sampler alternates between rounds "
                "where it finds improving points with high probability and rounds "
                "where it is stuck. 'Suggested delta_ref' is the 10% quantile of "
                "delta_t over non-collapsed rounds."]
        if approx:
            out += ["", "Note: this rounds.csv predates the delta_sampler column; "
                    "delta_s is approximated by removing the exploration floor "
                    "from delta_t, and p_ground includes exploration."]
        out.append("")
    else:
        out += ["(rounds.csv not found: delta statistics skipped.)", ""]

    # ---- cut relevance and effective temperature ------------------------------
    if os.path.exists(rpath):
        rr = load(rpath)
        if rr and "relevant_cuts" in rr[0]:
            out += ["## Cut relevance and effective temperature", "",
                    "A new cut is *relevant* if it removes a ground state of the "
                    "current integer master (cheapest point satisfying the cuts "
                    "already generated); every cut of the exact oracle is relevant. "
                    "T_eff is the temperature at which the Boltzmann distribution "
                    "on the points satisfying the current cuts has the same mean "
                    "cost as the sampler (0 = only cheapest points, inf = no better "
                    "than uniform); it is computed over rounds whose incumbent exists "
                    "and is not optimal. Separation rank: cost percentile, among the "
                    "points satisfying the current cuts, of the sampled infeasible "
                    "points that produce new cuts (0 = cheapest; uniform sampling "
                    "gives about 0.5); mean over all rounds.", "",
                    "| Method | New cuts | Relevant | Separation rank | median T_eff | T_eff = inf |",
                    "|---|---|---|---|---|---|"]
            agg = defaultdict(lambda: [0, 0, [], []])
            inst = defaultdict(lambda: defaultdict(lambda: [0, 0, [], []]))
            for r in rr:
                m, key = r["method"], (r["n"], r["instance_seed"])
                nc, rc = int(r["new_cuts"]), int(r["relevant_cuts"])
                agg[m][0] += nc
                agg[m][1] += rc
                inst[m][key][0] += nc
                inst[m][key][1] += rc
                sr = _f(r.get("sep_rank"))
                if not math.isnan(sr):
                    agg[m][3].append(sr)
                    inst[m][key][3].append(sr)
                if _b(r.get("has_incumbent_before")) and \
                        not _b(r["incumbent_optimal_before"]):
                    t = _f(r["T_eff"])
                    if not math.isnan(t):
                        agg[m][2].append(t)
                        inst[m][key][2].append(t)
            for m in methods:
                nc, rc, ts, srs = agg.get(m, [0, 0, [], []])
                ts = np.array(ts)
                medt = "--" if len(ts) == 0 else (
                    "inf" if np.median(ts) == np.inf else f"{np.median(ts):.1f}")
                rel = f"{rc / nc:.0%}" if nc else "--"
                srt = f"{np.mean(srs):.3f}" if srs else "--"
                inf_share = f"{np.mean(ts == np.inf):.0%}" if len(ts) else "--"
                out.append(f"| {m} | {nc} | {rel} | {srt} | {medt} | {inf_share} |")
            out += ["", "### Paired comparisons (per instance)", "",
                    "Wilcoxon signed-rank on the per-instance fraction of relevant "
                    "cuts, mean separation rank, and median T_eff (inf ranked highest).",
                    "", "| A | B | Instances | relevant A / B | p | sep. rank A / B | p | "
                    "median T_eff A / B | p |",
                    "|---|---|---|---|---|---|---|---|---|"]
            teff_ratio = []
            for a, b in itertools.combinations([m for m in methods if m in inst], 2):
                ks = sorted(set(inst[a]) & set(inst[b]))
                ks_rel = [k for k in ks if inst[a][k][0] and inst[b][k][0]]
                ra = [inst[a][k][1] / inst[a][k][0] for k in ks_rel]
                rb = [inst[b][k][1] / inst[b][k][0] for k in ks_rel]
                ks_t = [k for k in ks if inst[a][k][2] and inst[b][k][2]]
                ta = [min(np.median(inst[a][k][2]), 1e9) for k in ks_t]
                tb = [min(np.median(inst[b][k][2]), 1e9) for k in ks_t]
                if len(ks_rel) < 2 and len(ks_t) < 2:
                    continue
                ks_s = [k for k in ks if inst[a][k][3] and inst[b][k][3]]
                sa = [np.mean(inst[a][k][3]) for k in ks_s]
                sb = [np.mean(inst[b][k][3]) for k in ks_s]
                _, pr = paired_wilcoxon(ra, rb)
                _, ps = paired_wilcoxon(sa, sb)
                _, pt = paired_wilcoxon(ta, tb)
                fin = [(x, y) for x, y in zip(ta, tb) if 0 < x < 1e9 and 0 < y < 1e9]
                if len(fin) >= 2:
                    lt = [math.log(x / y) for x, y in fin]
                    lo, hi = bootstrap_ci(lt, np.mean)
                    teff_ratio.append((a, b, len(fin), math.exp(np.mean(lt)),
                                       math.exp(lo), math.exp(hi)))
                fmt = lambda p: "--" if math.isnan(p) else f"{p:.3f}"
                ft = lambda v: "inf" if v >= 1e9 else f"{v:.1f}"
                out.append(
                    f"| {a} | {b} | {len(ks_rel)} | "
                    f"{(np.mean(ra) if ra else math.nan):.0%} / {(np.mean(rb) if rb else math.nan):.0%} | "
                    f"{fmt(pr)} | "
                    f"{(f'{np.mean(sa):.3f}' if sa else '--')} / {(f'{np.mean(sb):.3f}' if sb else '--')} | "
                    f"{fmt(ps)} | {ft(np.median(ta)) if ta else '--'} / "
                    f"{ft(np.median(tb)) if tb else '--'} | {fmt(pt)} |")
            if teff_ratio:
                out += ["", "Effective temperature, geometric-mean ratio A/B over "
                        "instances where both are finite and positive (below 1: A "
                        "samples colder), 95% bootstrap interval:", "",
                        "| A | B | Instances | T_eff, A/B |", "|---|---|---|---|"]
                for a, b, nn, r_, lo, hi in teff_ratio:
                    out.append(f"| {a} | {b} | {nn} | {r_:.2f} [{lo:.2f}, {hi:.2f}] |")
            out.append("")

    text = "\n".join(out)
    with open(os.path.join(d, "analysis.md"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
