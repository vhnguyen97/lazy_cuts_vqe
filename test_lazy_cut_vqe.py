"""Sanity checks. Run with:  python -m pytest -q   (or  python test_lazy_cut_vqe.py)"""
import math

import numpy as np

from lazy_cut_vqe import (Circuit, Config, DerangementSpace, birkhoff, calibrated_R,
                          cycles, lp_certificate_bound, random_costs, run,
                          sec_violation, separate, solve_lp)


def _space(n=5, seed=7):
    return DerangementSpace(n, random_costs(n, seed))


def test_space_size_and_tours():
    sp = _space(6)
    assert sp.D == 265                                  # !6
    assert sp.is_tour.sum() == math.factorial(5)        # (n-1)! tours
    for i in np.flatnonzero(sp.is_tour)[:20]:
        assert len(cycles(sp.perms[i])) == 1


def test_swaps_stay_in_derangements():
    sp = _space(6)
    for S in sp.swap:
        assert np.all(S[S] == np.arange(sp.D))
        assert np.all(sp.perms[S] != np.arange(sp.n))


def test_quantum_norm_and_gradient():
    sp = _space(5)
    rng = np.random.default_rng(0)
    for mode in ("quantum", "stochastic"):
        c = Circuit(sp, 2, mode)
        th = rng.uniform(-1, 1, c.n_params)
        starts = [0, 3, 7]
        assert abs(c.distribution(th, starts).sum() - 1) < 1e-12
        h = rng.normal(size=sp.D)
        E, g = c.energy_and_grad(th, starts, h)
        eps = 1e-6
        for j in range(0, c.n_params, 3):
            e = np.zeros_like(th)
            e[j] = eps
            fd = (c.energy_and_grad(th + e, starts, h)[0]
                  - c.energy_and_grad(th - e, starts, h)[0]) / (2 * eps)
            assert abs(fd - g[j]) < 1e-6, (mode, j, fd, g[j])


def test_separation_and_violation():
    sp = _space(6)
    for i in range(0, sp.D, 17):
        p = sp.perms[i]
        cuts = separate(p)
        assert (len(cuts) == 0) == bool(sp.is_tour[i])
        k = len(cycles(p))
        assert len(cuts) == (0 if k == 1 else 1 if k == 2 else k)
        for S in cuts:
            assert 0 not in S and 2 <= len(S) <= sp.n - 2
            assert sec_violation(sp, S)[i]


def test_complement_secs_equivalent():
    """SEC(S) and SEC(V minus S) are violated by exactly the same cycle covers."""
    sp = _space(7)
    full = frozenset(range(7))
    for S in [frozenset({1, 2}), frozenset({3, 4, 5}), frozenset({1, 2, 3, 4})]:
        assert np.array_equal(sec_violation(sp, S), sec_violation(sp, full - S))
    # ... and give the same LP bound
    a, _ = solve_lp(sp.costs, [frozenset({1, 2, 3})])
    b, _ = solve_lp(sp.costs, [full - frozenset({1, 2, 3})])
    assert abs(a - b) < 1e-7


def test_lp_and_birkhoff():
    sp = _space(6)
    val, X = solve_lp(sp.costs, [])
    assert np.allclose(X.sum(0), 1) and np.allclose(X.sum(1), 1)
    comps = birkhoff(X)
    rec = sum(w * np.eye(6)[p] for w, p in comps)
    assert np.allclose(rec, X, atol=1e-6)
    for _, p in comps:
        assert np.all(p != np.arange(6))


def test_exact_oracle_finds_optimum():
    for seed in range(7, 12):
        sp = _space(6, seed)
        r = run(sp, Config(method="exact", certify=False, max_rounds=200), seed)
        assert r.summary["optimal"], r.summary
        assert r.summary["stop"] == "exact_certified"


def test_vqe_loop_runs():
    sp = _space(5)
    r = run(sp, Config(method="lp+vqe", max_rounds=5, restarts=1, maxiter=30), 1)
    assert r.summary["found_tour"] or r.summary["rounds"] == 5


def test_mix_init_and_calibrated_stop():
    sp = _space(5)
    r = run(sp, Config(method="mix+vqe", max_rounds=8, restarts=1, maxiter=30,
                       explore=0.05, stop="calibrated", certify=False), 3)
    s = r.summary
    assert s["R_calibrated"] >= 1 and s["N_bound"] > 0
    assert s["stop"] in ("calibrated_R", "max_rounds")


def test_certificate_rounding_and_R():
    c = random_costs(5, 1)
    assert lp_certificate_bound(145.5, c) == 146
    assert lp_certificate_bound(145.0000001, c) == 145
    assert calibrated_R(100, 0.5, 0.05) == math.ceil(math.log(101 / 0.05) / 0.5)


def test_at_optimum_and_time_to_optimum():
    sp = _space(6, 9)
    r = run(sp, Config(method="lp+vqe", stop="at-optimum", max_rounds=40,
                       restarts=1, maxiter=40, shots=50), 2).summary
    if r["optimal"]:
        assert r["stop"] == "at_optimum"
        assert r["rounds"] == r["first_opt_round"]
        assert r["samples_at_opt"] == 50 * r["rounds"]


def test_dynamic_N_is_tighter():
    from lazy_cut_vqe import dynamic_N, productive_round_bound
    c = random_costs(7, 3)
    assert dynamic_N(7, c, 10, 150.0, 140.0) < productive_round_bound(7, c)


def test_tw_feasibility_and_cut_validity():
    from lazy_cut_vqe import make_problem
    for seed in (7, 8):
        space, prob = make_problem("atsptw", 6, seed, 300)
        c = space.costs
        assert prob.feasible.sum() >= 1          # the hidden tour is feasible
        for idx in np.flatnonzero(space.is_tour):
            p, t, v, ok = space.perms[idx], 0.0, 0, True
            for _ in range(5):
                u = int(p[v])
                t = max(t + c[v, u], prob.a[u])
                ok &= t <= prob.b[u] + 1e-9
                v = u
            assert ok == prob.feasible[idx]
        for idx in range(0, space.D, 5):
            if prob.feasible[idx]:
                continue
            cuts = prob.separate(space.perms[idx])
            assert cuts                              # infeasible => some cut
            for cut in cuts:
                v = prob.violation(cut)
                assert v[idx] and not np.any(v & prob.feasible)


def test_tw_exact_oracle():
    from lazy_cut_vqe import make_problem
    space, prob = make_problem("atsptw", 6, 9, 300)
    r = run(space, Config(method="exact", certify=False, max_rounds=1000), 0, prob).summary
    assert r["optimal"] and r["stop"] == "exact_certified"


def test_objective_cut():
    """With the objective cut, the exact oracle still solves the problem, and
    every non-penalized state of the sampled objective is an improving point."""
    for seed in (9, 16):
        sp = _space(6, seed)
        r = run(sp, Config(method="exact", certify=False, objective_cut=True,
                           max_rounds=200), seed).summary
        assert r["optimal"] and r["stop"] == "exact_certified"
    sp = _space(6, 9)
    r = run(sp, Config(method="rand+vqe", objective_cut=True, stop="at-optimum",
                       max_rounds=40, restarts=1, maxiter=40, shots=20,
                       explore=0.1), 1)
    for rd in r.rounds:
        if rd["has_incumbent_before"]:
            # points satisfying every penalty are improving: p_F = p_improve
            assert abs(rd["p_F"] - rd["p_improve_shot"]) < 1e-12


def test_incumbent_start():
    sp = _space(6, 9)
    r = run(sp, Config(method="inc+vqe", objective_cut=True, stop="at-optimum",
                       max_rounds=40, restarts=1, maxiter=40, shots=20,
                       explore=0.1), 1).summary
    assert r["found_tour"]


def test_grover_sampler():
    from lazy_cut_vqe import grover_round
    rng = np.random.default_rng(0)
    D = 4000
    marked = np.zeros(D, dtype=bool)
    marked[:4] = True                       # |G|/D = 1e-3
    g = grover_round(marked, 30, rng)
    assert g["counts"].sum() == 30 and 0 < g["delta"] <= 1
    # amplitude amplification beats uniform sampling at equal query budget
    uniform_delta = 1 - (1 - 4 / D) ** g["queries"]
    assert g["delta"] > uniform_delta
    # empty marked set: never marked, delta = 0
    g0 = grover_round(np.zeros(D, dtype=bool), 10, rng)
    assert g0["delta"] == 0 and g0["queries"] >= 10
    sp = _space(6, 9)
    r = run(sp, Config(method="grover", stop="at-optimum", max_rounds=200,
                       shots=5), 1).summary
    assert r["optimal"] and r["queries_at_opt"] >= r["samples_at_opt"]


def test_amplified_round():
    from lazy_cut_vqe import amplified_round
    rng = np.random.default_rng(1)
    D = 3000
    marked = np.zeros(D, dtype=bool)
    marked[:10] = True
    P = np.full(D, 0.5 / (D - 10))
    P[:10] = 0.0
    P[0] = 0.5 * 0.002          # member 0: marked mass 1e-3, all on state 0
    P[10:] = (1 - P[0]) / (D - 10)
    dists = np.vstack([P, P])
    g = amplified_round(dists, marked, 40, rng)
    assert abs(g["p_pre"] - P[0]) < 1e-12
    assert g["delta"] > 1 - (1 - P[0]) ** g["queries"]     # beats plain sampling
    hits = np.flatnonzero(g["counts"][:10])
    assert set(hits) <= {0}       # marked outcomes keep the circuit's distribution
    sp = _space(6, 9)
    r = run(sp, Config(method="rand+vqeaa", objective_cut=True, stop="at-optimum",
                       max_rounds=60, restarts=1, maxiter=40, shots=10), 2).summary
    assert r["found_tour"]


def test_boltzmann_limits():
    sp = _space(6, 9)
    cold = run(sp, Config(method="boltz:0.01", certify=False, objective_cut=True,
                          stop="at-optimum", max_rounds=50, shots=1), 0).summary
    exact = run(sp, Config(method="exact", certify=False, objective_cut=True,
                           stop="at-optimum", max_rounds=50), 0).summary
    assert cold["optimal"] and cold["first_opt_round"] == exact["first_opt_round"]
    r = run(sp, Config(method="boltz:1e9", objective_cut=True, stop="at-optimum",
                       max_rounds=3, shots=5), 0)
    # very hot: uniform; delta_t equals uniform's improvement probability
    assert all(abs(rd["p_F"] - rd["p_improve_shot"]) < 1e-12
               for rd in r.rounds if rd["has_incumbent_before"])


def test_relevance_and_temperature():
    from lazy_cut_vqe import effective_temperature
    c = np.array([1.0, 2.0, 3.0, 4.0])
    F = np.ones(4, dtype=bool)
    for T in (0.3, 1.0, 5.0):
        p = np.exp(-c / T)
        p /= p.sum()
        assert abs(effective_temperature(p, c, F) - T) / T < 1e-6
    assert effective_temperature(np.array([1.0, 0, 0, 0]), c, F) == 0.0
    assert effective_temperature(np.full(4, 0.25), c, F) == math.inf
    sp = _space(6, 16)
    r = run(sp, Config(method="exact", certify=False, max_rounds=100), 0).summary
    assert r["relevant_cut_frac"] == 1.0         # exact oracle: always relevant
    r = run(sp, Config(method="uniform", certify=False, max_rounds=5, shots=20), 0).summary
    assert 0.0 <= r["relevant_cut_frac"] <= 1.0


def test_gap_space_and_cuts():
    from lazy_cut_vqe import make_problem
    space, prob = make_problem("gap", 6, 7, gap_bins=3)
    assert space.D == 3 ** 6
    for S in space.swap:
        assert np.all(S[S] == np.arange(space.D))
    for idx in range(0, space.D, 11):
        a = space.perms[idx]
        assert space.index_of(a) == idx
        if prob.feasible[idx]:
            assert prob.separate(a) == []
            continue
        cuts = prob.separate(a)
        assert cuts
        for cut in cuts:
            v = prob.violation(cut)
            assert v[idx] and not np.any(v & prob.feasible)
    r = run(space, Config(method="exact", certify=False, max_rounds=10000), 0, prob).summary
    assert r["optimal"] and r["stop"] == "exact_certified"
    r = run(space, Config(method="lp+vqe", objective_cut=True, stop="at-optimum",
                          max_rounds=30, restarts=1, maxiter=30, shots=10), 1, prob).summary
    assert r["found_tour"] or r["rounds"] == 30
    r = run(space, Config(method="lp+bvn", max_rounds=5, shots=10), 1, prob).summary
    assert r["rounds"] >= 1


def test_qaoa_circuit():
    from lazy_cut_vqe import QAOACircuit
    sp = _space(5)
    rng = np.random.default_rng(3)
    q = QAOACircuit(sp, 2)
    h = rng.normal(size=sp.D)
    q.set_phase(h, sp.cost)
    th = rng.uniform(-1, 1, q.n_params)
    starts = [0, 5]
    assert abs(q.distribution(th, starts).sum() - 1) < 1e-12
    E, g = q.energy_and_grad(th, starts, h)
    eps = 1e-6
    phase_idx = [j for j, (k, _) in enumerate(q.gates) if k == "phase"]
    for j in phase_idx + list(range(0, q.n_params, 5)):
        e = np.zeros_like(th)
        e[j] = eps
        fd = (q.energy_and_grad(th + e, starts, h)[0]
              - q.energy_and_grad(th - e, starts, h)[0]) / (2 * eps)
        assert abs(fd - g[j]) < 1e-6, (j, fd, g[j])
    # with zero phase angles the circuit reduces to the swap-only ansatz
    c = Circuit(sp, 2, "quantum")
    th0 = th.copy()
    th0[phase_idx] = 0.0
    mix_only = np.delete(th0, phase_idx)
    assert np.allclose(q.distribution(th0, starts), c.distribution(mix_only, starts))
    r = run(sp, Config(method="rand+qaoa", layers=2, objective_cut=True, stop="at-optimum",
                       max_rounds=20, restarts=1, maxiter=30, shots=10), 1).summary
    assert r["found_tour"]


def test_cvar_gradient():
    from lazy_cut_vqe import QAOACircuit, cvar_objective
    sp = _space(5)
    rng = np.random.default_rng(5)
    for circ in (Circuit(sp, 2, "quantum"), Circuit(sp, 2, "stochastic"),
                 QAOACircuit(sp, 2)):
        h = rng.normal(size=sp.D)
        if isinstance(circ, QAOACircuit):
            circ.set_phase(h, sp.cost)
        th = rng.uniform(-1, 1, circ.n_params)
        starts = [0, 4]
        v, g = cvar_objective(circ, th, starts, h, 0.2)
        eps = 1e-6
        for j in range(0, circ.n_params, 7):
            e = np.zeros_like(th)
            e[j] = eps
            fd = (cvar_objective(circ, th + e, starts, h, 0.2)[0]
                  - cvar_objective(circ, th - e, starts, h, 0.2)[0]) / (2 * eps)
            assert abs(fd - g[j]) < 1e-5, (type(circ).__name__, j, fd, g[j])
    r = run(sp, Config(method="rand+qaoa", layers=2, objective="cvar", objective_cut=True,
                       stop="at-optimum", max_rounds=20, restarts=1, maxiter=30,
                       shots=10), 1).summary
    assert r["found_tour"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
