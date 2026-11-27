"""Resource estimate for the lazy-cut scheme on a gate-based device.

    python resources.py [--instances 5] [--seed 2000] [--sampler boltz:100]

Encodings (natural variables only):
  ATSP / ATSP-TW : one qubit per arc variable x_ij, i != j   -> n(n-1) qubits
  GAP            : one qubit per assignment variable x_ib    -> m k qubits

Gate model (counts in CNOTs; single-qubit gates are not counted):
  Toffoli = 6 CNOT; Fredkin = Toffoli + 2 CNOT = 8 CNOT;
  k-controlled X with k-2 clean ancillas = (2k-3) Toffolis (k >= 3);
  k-controlled phase = 2(k-1) Toffolis + 2 CNOT (k >= 2), 2 CNOT for k = 1.
  exp(-i theta S) for an involution S: Hadamard / controlled-S / RZ /
  controlled-S / Hadamard with one ancilla (exact), i.e. 2 controlled-S.

What has to be compiled depends on the sampler:
  * swap ansatz (vqe): mixers only. The energy is diagonal and is evaluated
    classically on the measured bit strings, so the generated cuts cost no
    quantum resources at all;
  * alternating ansatz (qaoa): mixers plus, per phase layer, the cost
    (single-qubit rotations), one controlled phase per generated cut, and the
    objective cut (a comparator on a cost register);
  * amplitude amplification: the same indicators, used as an oracle.

The sizes of the generated cuts are measured by running the loop with a
sampler (by default the exact Boltzmann distribution at T = 100, whose
effective temperature is close to that of the circuits) on hard instances.
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict

import numpy as np

from lazy_cut_vqe import Config, make_problem, run
from run_experiments import select_instances

TOF = 6


def cphase(k: int) -> int:
    """CNOTs of a k-controlled phase (k - 1 clean ancillas)."""
    if k <= 0:
        return 0
    if k == 1:
        return 2
    return 2 * (k - 1) * TOF + 2


def ckx(k: int) -> int:
    """CNOTs of a k-controlled X (k - 2 clean ancillas)."""
    if k == 1:
        return 1
    if k == 2:
        return TOF
    return (2 * k - 3) * TOF


def sec_cost(s: int) -> int:
    """SEC on S (|S| = s) in the one-hot arc encoding: y_i = XOR of x_ij,
    j in S (rows are one-hot, so XOR = OR), computed and uncomputed with
    s(s-1) CNOTs each way, then an s-controlled phase on the y_i."""
    return 2 * s * (s - 1) + cphase(s)


def path_cost(m: int) -> int:
    """Infeasible-path inequality with m arcs: m-controlled phase."""
    return cphase(m)


def cover_cost(s: int) -> int:
    """Cover inequality on s items of one bin: s-controlled phase."""
    return cphase(s)


def objective_cut_cost(n_vars: int, bits: int) -> int:
    """Comparator c(x) >= u with a QFT adder on a `bits`-qubit register:
    QFT and inverse QFT (about bits(bits-1) CNOTs each), one controlled
    constant addition per variable (2 bits CNOTs each), constant subtraction
    and sign test with single-qubit gates; everything computed and
    uncomputed."""
    return 2 * (2 * bits * (bits - 1) + 2 * bits * n_vars)


def atsp_mixer_gate(n: int) -> int:
    """exp(-i theta S_ab) on the one-hot arc encoding: two controlled row
    swaps. The control bit (ancilla AND not x_ab AND not x_ba, which
    excludes fixed points) is computed and uncomputed with a 3-controlled X;
    the row swap is n-2 Fredkin gates."""
    controlled_swap = 2 * ckx(3) + 8 * (n - 2)
    return 2 * controlled_swap


def gap_mixer_gate() -> int:
    """exp(-i theta SWAP) on two qubits: at most 3 CNOTs."""
    return 3


def measure_cut_sizes(kind, n, k, seed0, count, sampler, width):
    insts = select_instances([n], seed0, count, "hard", 1000, (kind, width, k))
    sizes = defaultdict(list)
    at_opt = []
    for inst in insts:
        space, prob = make_problem(kind, n, inst["instance_seed"], width, k)
        seen, orig = set(), prob.separate

        def logged(p, _orig=orig, _seen=seen):
            cuts = _orig(p)
            for c in cuts:
                if c not in _seen:
                    _seen.add(c)
                    if c[0] == "sec":
                        sizes["sec"].append(len(c[1]))
                    elif c[0] == "path":
                        sizes["path"].append(len(c[1]) - 1)
                    elif c[0] == "cover":
                        sizes["cover"].append(len(c[2]))
            return cuts

        prob.separate = logged
        r = run(space, Config(method=sampler, objective_cut=True, certify=False,
                              stop="at-optimum", shots=20, max_rounds=60), 1, prob)
        at_opt.append(r.summary["cuts_at_opt"])
    return sizes, float(np.nanmedian(at_opt)), insts, space, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--sampler", default="boltz:100")
    ap.add_argument("--layers", type=int, default=2)
    a = ap.parse_args()
    L = a.layers

    rows = []
    for kind, n, k in (("atsp", 8, 3), ("atsptw", 8, 3), ("gap", 8, 3)):
        sizes, med_cuts, insts, space, prob = measure_cut_sizes(
            kind, n, k, a.seed, a.instances, a.sampler, 400.0)
        if kind == "gap":
            n_vars = n * k
            cmax_sum = float(space.costs.max(axis=1).sum())
            mixer_layer = (n * k * (k - 1) // 2) * gap_mixer_gate()
            per_cut = [cover_cost(s) for s in sizes["cover"]]
            slack = int(sum(math.ceil(math.log2(c + 1)) for c in prob.cap))
            direct = f"{n_vars + slack} (assignment + {slack} slack qubits)"
        else:
            n_vars = n * (n - 1)
            off = space.costs[~np.eye(n, dtype=bool)]
            cmax_sum = float(np.sort(off)[-n:].sum())
            mixer_layer = (n * (n - 1) // 2) * atsp_mixer_gate(n)
            per_cut = [sec_cost(s) for s in sizes["sec"]] + \
                      [path_cost(m) for m in sizes.get("path", [])]
            # Miller-Tucker-Zemlin compact formulation: order variables u_i in
            # {1..n-1} for i != depot and one slack register per inequality
            # u_i - u_j + (n-1) x_ij <= n-2 (slack range 0..2(n-2)).
            u_bits = (n - 1) * math.ceil(math.log2(n - 1))
            mtz_slack = (n - 1) * (n - 2) * math.ceil(math.log2(2 * (n - 2) + 1))
            direct = f"{n_vars + u_bits + mtz_slack} (MTZ: order + slack qubits)"
            if kind == "atsptw":
                horizon = float(np.max(prob.b[np.isfinite(prob.b)])) + float(off.max())
                tb = math.ceil(math.log2(horizon + 1))
                # time variables, big-M arc inequalities and window bounds,
                # each with a slack register
                n_arc_ineq = (n - 1) * (n - 1)
                big_m_bits = math.ceil(math.log2(2 * horizon + 1))
                tw_q = n_vars + (n - 1) * tb + n_arc_ineq * big_m_bits + 2 * (n - 1) * tb
                direct = f"{tw_q} (time variables + big-M slack qubits)"
        bits = math.ceil(math.log2(cmax_sum + 1)) + 1
        mean_cut = float(np.mean(per_cut))
        phase_layer = med_cuts * mean_cut + objective_cut_cost(n_vars, bits)
        circuit_vqe = L * mixer_layer
        circuit_qaoa = L * mixer_layer + (L - 1) * phase_layer
        size_str = ", ".join(f"{t}: mean {np.mean(v):.1f}, max {max(v)}"
                             for t, v in sizes.items())
        rows.append(dict(problem=kind, qubits=n_vars, direct=direct,
                         mixer_layer=mixer_layer, cut_sizes=size_str,
                         mean_cut_cnot=mean_cut, med_cuts=med_cuts,
                         objcut=objective_cut_cost(n_vars, bits),
                         phase_layer=phase_layer, vqe=circuit_vqe, qaoa=circuit_qaoa))

    print("Resource estimate (CNOT counts; single-qubit gates not counted)\n")
    for r in rows:
        print(f"== {r['problem']}")
        print(f"  qubits (natural variables):      {r['qubits']}")
        print(f"  direct / compact encoding:       {r['direct']}")
        print(f"  generated cuts: {r['cut_sizes']}")
        print(f"  median cuts at optimum ({a.sampler}): {r['med_cuts']:.0f}")
        print(f"  CNOTs per mixer layer:           {r['mixer_layer']}")
        print(f"  CNOTs per compiled cut (mean):   {r['mean_cut_cnot']:.0f}")
        print(f"  CNOTs of the objective cut:      {r['objcut']}")
        print(f"  CNOTs per phase layer:           {r['phase_layer']:.0f}")
        print(f"  circuit, swap ansatz ({L} layers):        {r['vqe']:.0f}  (cuts not compiled)")
        print(f"  circuit, alternating ansatz ({L} layers): {r['qaoa']:.0f}")
        print()


if __name__ == "__main__":
    main()
