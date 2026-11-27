"""Pure lazy-cut cutting-plane loop for the ATSP with a variational sampler.

Implements the scheme of the draft "Quantum Integer Sampling with Lazy
Constraint Generation" (v2):

* embedded constraints: assignment equalities, enforced by working in the
  space of derangements (cycle covers without fixed points);
* lazy constraints: subtour-elimination constraints (SECs), generated only
  from sampled integer points;
* sampler: a permutation-preserving variational circuit (exact statevector
  simulation over derangements), or one of several baselines;
* diagnostics required by Theorem 1: per-round improvement probability
  delta_t, ground-state probability, mass on F_t;
* stopping rules: R consecutive non-productive rounds (Theorem 1), LP-bound
  certificate (Proposition 2b), or the legacy "no new SEC" rule.

The simulator stores a vector of dimension !n (number of derangements), so it
is only meant for small n (n <= 9 in practice).
"""
from __future__ import annotations

# Bumped whenever the samplers, the loop or the output columns change; the
# driver refuses to run with a module of another version.
VERSION = "2026-10-27"

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog, minimize

# ---------------------------------------------------------------------------
# Instance and state space
# ---------------------------------------------------------------------------


def random_costs(n: int, seed: int, low: int = 1, high: int = 99) -> np.ndarray:
    """Directed costs drawn uniformly from {low, ..., high}; zero diagonal."""
    rng = np.random.default_rng(seed)
    c = rng.integers(low, high + 1, size=(n, n)).astype(float)
    np.fill_diagonal(c, 0.0)
    return c


class DerangementSpace:
    """All derangements of {0..n-1}, with costs, tour flags and swap tables.

    A basis state is a derangement p, where p[i] is the successor of city i.
    """

    def __init__(self, n: int, costs: np.ndarray):
        self.n = n
        self.costs = costs
        perms = [p for p in itertools.permutations(range(n))
                 if all(p[i] != i for i in range(n))]
        self.perms = np.array(perms, dtype=np.int16)            # (D, n)
        self.D = len(perms)
        self._base = n ** np.arange(n - 1, -1, -1, dtype=np.int64)  # lexicographic
        self.keys = self.perms.astype(np.int64) @ self._base      # sorted
        assert np.all(np.diff(self.keys) > 0)
        self.cost = costs[np.arange(n), self.perms].sum(axis=1)   # (D,)
        self.is_tour = self._tour_mask()
        self.pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
        self.swap = [self._swap_table(a, b) for a, b in self.pairs]

    def _tour_mask(self) -> np.ndarray:
        cur = np.zeros(self.D, dtype=np.int64)
        early = np.zeros(self.D, dtype=bool)
        rows = np.arange(self.D)
        for _ in range(self.n - 1):
            cur = self.perms[rows, cur]
            early |= cur == 0
        return ~early

    def index_of(self, perm) -> int:
        key = int(np.asarray(perm, dtype=np.int64) @ self._base)
        i = int(np.searchsorted(self.keys, key))
        if i >= self.D or self.keys[i] != key:
            raise ValueError(f"{perm} is not a derangement")
        return i

    def _swap_table(self, a: int, b: int) -> np.ndarray:
        """Involution S_ab on basis indices: swap successors of a and b.

        If the swap would create a fixed point, the state is left unchanged,
        so the operator stays an involution on the derangement space.
        """
        q = self.perms.copy()
        q[:, [a, b]] = q[:, [b, a]]
        valid = (q[:, a] != a) & (q[:, b] != b)
        out = np.arange(self.D)
        keys = q[valid].astype(np.int64) @ self._base
        out[valid] = np.searchsorted(self.keys, keys)
        assert np.all(out[out] == np.arange(self.D))
        return out

    def optimum(self) -> tuple[float, int]:
        idx = np.flatnonzero(self.is_tour)
        j = idx[np.argmin(self.cost[idx])]
        return float(self.cost[j]), int(j)


def cycles(perm) -> list[list[int]]:
    """Cycle decomposition of a successor array."""
    n, seen, out = len(perm), [False] * len(perm), []
    for s in range(n):
        if not seen[s]:
            cyc, v = [], s
            while not seen[v]:
                seen[v] = True
                cyc.append(v)
                v = int(perm[v])
            out.append(cyc)
    return out


def canonical(S, n: int) -> frozenset:
    """Canonical representative of an SEC.

    Under the degree equations x(delta+(S)) = x(delta-(S)), hence the SECs of
    S and of its complement are equivalent (on the assignment polytope, and therefore
    on cycle covers). We keep the representative that does not contain city 0.
    """
    S = frozenset(S)
    return frozenset(range(n)) - S if 0 in S else S


def separate(perm) -> list[frozenset]:
    """Integer separation of a cycle cover (empty list if it is a tour).

    Each cycle S gives a violated SEC; it is stored in canonical form, so the
    cycle through city 0 yields the SEC of the union of the other cycles, and
    a cover with two cycles yields a single SEC.
    """
    n = len(perm)
    cyc = cycles(perm)
    if len(cyc) == 1:
        return []
    return list(dict.fromkeys(canonical(c, n) for c in cyc))


def sec_violation(space: DerangementSpace, S: frozenset) -> np.ndarray:
    """Boolean vector: basis states violating the SEC of S."""
    inside = np.zeros(space.n, dtype=bool)
    inside[list(S)] = True
    cols = sorted(S)
    return np.all(inside[space.perms[:, cols]], axis=1)


# ---------------------------------------------------------------------------
# Problems: embedded part = cycle covers; lazy part = problem-specific cuts
# ---------------------------------------------------------------------------


class ATSP:
    """ATSP: lazy SECs; a cycle cover is feasible iff it is a tour."""

    name = "atsp"

    def __init__(self, space: DerangementSpace):
        self.space, self.n = space, space.n
        self.feasible = space.is_tour

    def separate(self, perm) -> list:
        return [("sec", S) for S in separate(perm)]

    def violation(self, cut) -> np.ndarray:
        kind, data = cut
        if kind == "sec":
            return sec_violation(self.space, data)
        if kind == "path":
            ok = np.ones(self.space.D, dtype=bool)
            for i, j in zip(data[:-1], data[1:]):
                ok &= self.space.perms[:, i] == j
            return ok
        raise ValueError(cut)

    def optimum(self) -> tuple[float, int]:
        idx = np.flatnonzero(self.feasible)
        if len(idx) == 0:
            raise ValueError("instance has no feasible solution")
        j = idx[np.argmin(self.space.cost[idx])]
        return float(self.space.cost[j]), int(j)

    def n_lazy_total(self) -> int:
        return n_secs_total(self.n)

    def describe(self) -> dict:
        return dict(problem=self.name)

    # -- hooks used by run(); they encapsulate everything problem-specific --
    def _off(self):
        c = self.space.costs
        return c[~np.eye(self.n, dtype=bool)]

    def default_penalty(self) -> float:
        """A penalty M above Delta (Proposition 1)."""
        off = self._off()
        return self.n * (off.max() - off.min()) + 1.0

    def productive_round_bound(self, n_lazy: int) -> int:
        return productive_round_bound(self.n, self.space.costs, n_lazy)

    def dynamic_N(self, n_cuts, u, lp_bound, n_lazy) -> int:
        return dynamic_N(self.n, self.space.costs, n_cuts, u, lp_bound, n_lazy)

    def solve_lp(self, cuts):
        return solve_lp(self.space.costs, cuts)

    def certificate_bound(self, lp_val: float) -> float:
        return lp_certificate_bound(lp_val, self.space.costs)

    def lp_structure(self, X):
        """Birkhoff-von Neumann decomposition of the LP solution."""
        return birkhoff(X)

    def lp_starts(self, comps, count: int, rng) -> list:
        w = np.array([c[0] for c in comps])
        labels = rng.choice(len(comps), size=count, p=w)
        return [self.space.index_of(comps[k][1]) for k in labels]

    def lp_distribution(self, comps) -> np.ndarray:
        prob = np.zeros(self.space.D)
        for wgt, p in comps:
            prob[self.space.index_of(p)] += wgt
        return prob


class ATSPTW(ATSP):
    """ATSP with time windows.

    City 0 is the depot, left at time 0. Travel time equals arc cost; service
    at city j starts at max(arrival, a_j) and must start no later than b_j
    (waiting is allowed). There is no deadline for the return to the depot.

    Lazy cuts: SECs, and infeasible-path inequalities. For a path
    P = (v_0, ..., v_m) that cannot be traversed within the windows even when
    service at v_0 starts at its earliest time a_{v_0}, no feasible tour uses
    all arcs of P, hence x(v_0 v_1) + ... + x(v_{m-1} v_m) <= m - 1.
    Separating a fractional point against this family is hard in general;
    separating an integer point only requires simulating the route.
    """

    name = "atsptw"

    def __init__(self, space: DerangementSpace, a, b):
        super().__init__(space)
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.feasible = space.is_tour & self._time_feasible_mask()

    def _time_feasible_mask(self) -> np.ndarray:
        """Time feasibility of the depot cycle of every basis state."""
        sp, c = self.space, self.space.costs
        rows = np.arange(sp.D)
        cur = np.zeros(sp.D, dtype=np.int64)
        t = np.zeros(sp.D)
        ok = np.ones(sp.D, dtype=bool)
        done = np.zeros(sp.D, dtype=bool)
        for _ in range(self.n):
            nxt = sp.perms[rows, cur].astype(np.int64)
            back = nxt == 0
            t = np.where(done, t, np.maximum(t + c[cur, nxt], self.a[nxt]))
            ok &= done | back | (t <= self.b[nxt] + 1e-9)
            done |= back
            cur = np.where(done, cur, nxt)
        return ok

    def _traverse(self, path, t0):
        """Return the index k of the first window violation along path when
        service at path[0] starts at t0, or None if the path is feasible."""
        c, t = self.space.costs, t0
        for k in range(1, len(path)):
            t = max(t + c[path[k - 1], path[k]], self.a[path[k]])
            if t > self.b[path[k]] + 1e-9:
                return k
        return None

    def infeasible_path(self, perm):
        """Shortest infeasible path cut found on the depot cycle, or None."""
        route, v = [0], int(perm[0])
        while v != 0:
            route.append(v)
            v = int(perm[v])
        k = self._traverse(route, 0.0)
        if k is None:
            return None
        # strengthen: latest start j such that route[j..k] is infeasible even
        # when service at route[j] starts at its earliest time a_{route[j]}
        for j in range(k - 1, -1, -1):
            sub = route[j:k + 1]
            t0 = 0.0 if j == 0 else self.a[sub[0]]
            if self._traverse(sub, t0) is not None:
                return ("path", tuple(sub))
        return ("path", tuple(route[:k + 1]))  # not reached

    def separate(self, perm) -> list:
        cuts = super().separate(perm)
        ipc = self.infeasible_path(perm)
        if ipc is not None:
            cuts.append(ipc)
        return cuts

    def n_lazy_total(self) -> int:
        n = self.n
        paths = sum(math.perm(n, m + 1) for m in range(1, n))
        return n_secs_total(n) + paths

    def describe(self) -> dict:
        return dict(problem=self.name,
                    feasible_tours=int(self.feasible.sum()),
                    tours=int(self.space.is_tour.sum()))


def random_tw_instance(n: int, seed: int, width: float, low: int = 1,
                       high: int = 99):
    """Costs as in random_costs, and time windows built around a random tour
    so that the instance is feasible: if the hidden tour reaches city i at
    time s_i, then a_i = max(0, s_i - U[0, width/2]) and
    b_i = s_i + U[0, width/2], rounded to integers. Smaller widths give
    tighter windows and fewer feasible tours."""
    costs = random_costs(n, seed, low, high)
    rng = np.random.default_rng(seed + 1_000_003)
    order = [0] + list(rng.permutation(np.arange(1, n)))
    a, b = np.zeros(n), np.full(n, np.inf)
    t = 0.0
    for prev, cur in zip(order[:-1], order[1:]):
        t += costs[prev, cur]
        a[cur] = max(0.0, math.floor(t - rng.uniform(0, width / 2)))
        b[cur] = math.ceil(t + rng.uniform(0, width / 2))
    return costs, a, b


# ---------------------------------------------------------------------------
# Generalized assignment problem (GAP)
# ---------------------------------------------------------------------------


class AssignmentSpace:
    """All assignments of m items to k bins (one bin per item).

    Basis state = vector a with a[i] in {0, ..., k-1}; the one-hot equalities
    sum_b x_ib = 1 are embedded. States are enumerated in lexicographic order,
    so the index of a is sum_i a[i] k^(m-1-i). The mixer involutions move one
    item between two bins (the analogue of an XY mixer on that item's one-hot
    register); they preserve the embedded constraints.
    """

    def __init__(self, costs: np.ndarray):
        self.costs = np.asarray(costs, dtype=float)    # (m, k)
        self.n, self.k = self.costs.shape
        m, k = self.n, self.k
        self.perms = np.array(list(itertools.product(range(k), repeat=m)), dtype=np.int16)
        self.D = len(self.perms)
        self._base = k ** np.arange(m - 1, -1, -1, dtype=np.int64)
        self.cost = self.costs[np.arange(m), self.perms].sum(axis=1)
        self.pairs, self.swap = [], []
        for i in range(m):
            for b1 in range(k):
                for b2 in range(b1 + 1, k):
                    out = np.arange(self.D)
                    shift = (b2 - b1) * self._base[i]
                    out[self.perms[:, i] == b1] += shift
                    out[self.perms[:, i] == b2] -= shift
                    assert np.all(out[out] == np.arange(self.D))
                    self.pairs.append((i, b1, b2))
                    self.swap.append(out)

    def index_of(self, a) -> int:
        return int(np.asarray(a, dtype=np.int64) @ self._base)


class GAP:
    """Generalized assignment problem: min sum c_ib x_ib, each item in one bin,
    sum_i w_ib x_ib <= C_b for every bin b.

    Embedded: the assignment equalities. Lazy: cover inequalities. If the items
    S assigned to bin b overload it (sum_{i in S} w_ib > C_b), no feasible
    solution puts all of S in b, hence sum_{i in S} x_ib <= |S| - 1. Each
    capacity constraint is replaced by the covers met during the run, so no
    slack variables (slack qubits) are needed. Separating a fractional point
    against cover inequalities is NP-hard in general (for minimal covers of a
    knapsack constraint); separating an integer point only requires the bin
    loads.
    """

    name = "gap"

    def __init__(self, space: AssignmentSpace, weights, capacity):
        self.space, self.n, self.k = space, space.n, space.k
        self.w = np.asarray(weights, dtype=float)      # (m, k)
        self.cap = np.asarray(capacity, dtype=float)   # (k,)
        loads = np.stack([(self.w[:, b][None, :] * (space.perms == b)).sum(axis=1)
                          for b in range(self.k)], axis=1)
        self.feasible = np.all(loads <= self.cap[None, :] + 1e-9, axis=1)

    def separate(self, a) -> list:
        cuts = []
        for b in range(self.k):
            items = [i for i in range(self.n) if a[i] == b]
            load = sum(self.w[i, b] for i in items)
            if load > self.cap[b] + 1e-9:
                # minimal cover: drop items, lightest first, while still overloaded
                S = set(items)
                for i in sorted(items, key=lambda i: self.w[i, b]):
                    if load - self.w[i, b] > self.cap[b] + 1e-9:
                        S.discard(i)
                        load -= self.w[i, b]
                cuts.append(("cover", b, frozenset(S)))
        return cuts

    def violation(self, cut) -> np.ndarray:
        _, b, S = cut
        return np.all(self.space.perms[:, sorted(S)] == b, axis=1)

    def optimum(self):
        idx = np.flatnonzero(self.feasible)
        if len(idx) == 0:
            raise ValueError("instance has no feasible solution")
        j = idx[np.argmin(self.space.cost[idx])]
        return float(self.space.cost[j]), int(j)

    def n_lazy_total(self) -> int:
        return self.k * (2 ** self.n)

    def describe(self) -> dict:
        return dict(problem=self.name, feasible_assignments=int(self.feasible.sum()),
                    assignments=int(self.space.D))

    def _delta(self) -> float:
        c = self.space.costs
        return float((c.max(axis=1) - c.min(axis=1)).sum())

    def _integer(self) -> bool:
        c = self.space.costs
        return bool(np.all(np.abs(c - np.round(c)) < 1e-9))

    def default_penalty(self) -> float:
        return self._delta() + 1.0

    def productive_round_bound(self, n_lazy: int) -> int:
        return n_lazy + int(math.ceil(self._delta()))

    def dynamic_N(self, n_cuts, u, lp_bound, n_lazy) -> int:
        remaining = n_lazy - n_cuts
        if self._integer():
            top = u if u < math.inf else float(self.space.costs.max(axis=1).sum())
            return remaining + int(max(0, top - lp_bound)) + (1 if u == math.inf else 0)
        return remaining + int(math.ceil(self._delta()))

    def solve_lp(self, cuts):
        m, k = self.n, self.k
        c = self.space.costs.ravel()                    # x_ib at index i*k + b
        A_eq = np.zeros((m, m * k))
        for i in range(m):
            A_eq[i, i * k:(i + 1) * k] = 1.0
        A_ub, b_ub = [], []
        for _, b, S in cuts:
            row = np.zeros(m * k)
            for i in S:
                row[i * k + b] = 1.0
            A_ub.append(row)
            b_ub.append(len(S) - 1)
        res = linprog(c, A_ub=np.array(A_ub) if A_ub else None,
                      b_ub=np.array(b_ub) if b_ub else None, A_eq=A_eq,
                      b_eq=np.ones(m), bounds=(0, 1), method="highs")
        if res.status != 0:
            raise RuntimeError(f"LP failed: {res.message}")
        return float(res.fun), res.x.reshape(m, k)

    def certificate_bound(self, lp_val: float) -> float:
        return math.ceil(lp_val - 1e-6) if self._integer() else lp_val

    def lp_structure(self, X):
        return np.clip(X, 0.0, None) / np.clip(X, 0.0, None).sum(axis=1, keepdims=True)

    def lp_starts(self, X, count: int, rng) -> list:
        """Independent rounding: item i goes to bin b with probability X[i, b]."""
        cum = np.cumsum(X, axis=1)
        r = rng.random((count, self.n))
        a = np.minimum((r[:, :, None] > cum[None, :, :]).sum(axis=2), self.k - 1)
        return [self.space.index_of(row) for row in a]

    def lp_distribution(self, X) -> np.ndarray:
        P = X[np.arange(self.n), self.space.perms]       # (D, m)
        return P.prod(axis=1)


def random_gap_instance(m: int, k: int, seed: int):
    """Random GAP instance in the spirit of the classical 'type D' generator
    (costs inversely correlated with weights): w_ib uniform in {1, ..., 100},
    c_ib = 111 - w_ib + U{-10, ..., 10} (at least 1), capacity
    C_b = floor(0.8 sum_i w_ib / k)."""
    rng = np.random.default_rng(seed + 2_000_003)
    w = rng.integers(1, 101, size=(m, k)).astype(float)
    c = np.maximum(1.0, 111.0 - w + rng.integers(-10, 11, size=(m, k)))
    cap = np.floor(0.8 * w.sum(axis=0) / k)
    return c, w, cap


def make_problem(kind: str, n: int, seed: int, tw_width: float = 100.0,
                 gap_bins: int = 3):
    """Build (space, problem) for an instance."""
    if kind == "gap":
        c, w, cap = random_gap_instance(n, gap_bins, seed)
        space = AssignmentSpace(c)
        problem = GAP(space, w, cap)
        while not problem.feasible.any():               # rare: relax capacities
            cap = np.floor(cap * 1.05) + 1
            problem = GAP(space, w, cap)
        return space, problem
    if kind == "atsp":
        space = DerangementSpace(n, random_costs(n, seed))
        return space, ATSP(space)
    if kind == "atsptw":
        costs, a, b = random_tw_instance(n, seed, tw_width)
        space = DerangementSpace(n, costs)
        return space, ATSPTW(space, a, b)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# LP master and Birkhoff-von Neumann decomposition
# ---------------------------------------------------------------------------


def cut_row(cut):
    """Arcs (i, j) and right-hand side of a lazy inequality sum x_ij <= rhs.

    Accepted forms: a frozenset S or ("sec", S) for the SEC of S, and
    ("path", (v_0, ..., v_m)) for the infeasible-path inequality
    x(v_0 v_1) + ... + x(v_{m-1} v_m) <= m - 1.
    """
    if isinstance(cut, frozenset):
        cut = ("sec", cut)
    kind, data = cut
    if kind == "sec":
        return [(i, j) for i in data for j in data if i != j], len(data) - 1
    if kind == "path":
        arcs = list(zip(data[:-1], data[1:]))
        return arcs, len(arcs) - 1
    raise ValueError(f"unknown cut {cut}")


def solve_lp(costs: np.ndarray, cuts) -> tuple[float, np.ndarray]:
    """LP relaxation of the assignment master with the given lazy cuts."""
    n = costs.shape[0]
    arcs = [(i, j) for i in range(n) for j in range(n) if i != j]
    col = {a: k for k, a in enumerate(arcs)}
    m = len(arcs)
    A_eq = np.zeros((2 * n, m))
    for (i, j), k in col.items():
        A_eq[i, k] = 1.0
        A_eq[n + j, k] = 1.0
    b_eq = np.ones(2 * n)
    A_ub, b_ub = [], []
    for cut in cuts:
        row = np.zeros(m)
        arcs_c, rhs = cut_row(cut)
        for a in arcs_c:
            row[col[a]] = 1.0
        A_ub.append(row)
        b_ub.append(rhs)
    res = linprog(np.array([costs[a] for a in arcs]),
                  A_ub=np.array(A_ub) if A_ub else None,
                  b_ub=np.array(b_ub) if b_ub else None,
                  A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    X = np.zeros((n, n))
    for (i, j), k in col.items():
        X[i, j] = res.x[k]
    return float(res.fun), X


def birkhoff(X: np.ndarray, tol: float = 1e-9):
    """Birkhoff-von Neumann decomposition of a doubly stochastic matrix.

    Returns a list of (weight, successor array). With a zero diagonal, every
    component is a derangement.
    """
    X = X.copy()
    X[X < tol] = 0.0
    comps, total = [], 0.0
    for _ in range(X.size):
        if total >= 1.0 - 1e-7:
            break
        support = X > tol
        rows, perm = linear_sum_assignment(np.where(support, 0.0, 1.0))
        if not np.all(support[rows, perm]):
            break  # numerical residue
        lam = float(X[rows, perm].min())
        X[rows, perm] -= lam
        comps.append((lam, perm.copy()))
        total += lam
    w = np.array([c[0] for c in comps])
    w /= w.sum()
    return [(float(wi), p) for wi, (_, p) in zip(w, comps)]


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


class Circuit:
    """Layered ansatz of partial swaps U_ab(theta) = cos(theta) I - i sin(theta) S_ab.

    mode="quantum": exact statevector, objective = mean_k <psi_k|H|psi_k>.
    mode="stochastic": classical analogue with the same gates acting on
    probabilities, p -> cos^2 p + sin^2 S p (no interference). Comparing the
    two isolates the contribution of interference.
    """

    def __init__(self, space: DerangementSpace, layers: int, mode: str):
        assert mode in ("quantum", "stochastic")
        self.space, self.mode = space, mode
        self.gates = [g for _ in range(layers) for g in range(len(space.pairs))]
        self.n_params = len(self.gates)

    def _init(self, starts):
        K, D = len(starts), self.space.D
        dtype = complex if self.mode == "quantum" else float
        v = np.zeros((K, D), dtype=dtype)
        v[np.arange(K), starts] = 1.0
        return v

    def distribution(self, theta, starts) -> np.ndarray:
        return self.member_distributions(theta, starts).mean(axis=0)

    def member_distributions(self, theta, starts) -> np.ndarray:
        """Measurement distribution of each ensemble member, shape (K, D)."""
        v = self._init(starts)
        for t, g in zip(theta, self.gates):
            S = self.space.swap[g]
            if self.mode == "quantum":
                v = math.cos(t) * v - 1j * math.sin(t) * v[:, S]
            else:
                c2 = math.cos(t) ** 2
                v = c2 * v + (1.0 - c2) * v[:, S]
        p = np.abs(v) ** 2 if self.mode == "quantum" else v
        return p

    def energy_and_grad(self, theta, starts, h):
        if self.mode == "quantum":
            return self._eg_quantum(theta, starts, h)
        return self._eg_stochastic(theta, starts, h)

    def _eg_quantum(self, theta, starts, h):
        K = len(starts)
        psi = self._init(starts)
        for t, g in zip(theta, self.gates):
            psi = math.cos(t) * psi - 1j * math.sin(t) * psi[:, self.space.swap[g]]
        E = float(np.sum(h * np.abs(psi) ** 2) / K)
        lam = h * psi
        grad = np.zeros(len(theta))
        # Adjoint pass. dU/dtheta = -i S U, so dE/dtheta_j = 2 Re <lam_j| -i S_j psi_j>.
        for j in range(len(theta) - 1, -1, -1):
            S = self.space.swap[self.gates[j]]
            grad[j] = 2.0 * np.real(np.vdot(lam, -1j * psi[:, S])) / K
            c, s = math.cos(theta[j]), math.sin(theta[j])
            psi = c * psi + 1j * s * psi[:, S]      # U_j^dagger
            lam = c * lam + 1j * s * lam[:, S]
        return E, grad

    def _eg_stochastic(self, theta, starts, h):
        K = len(starts)
        p = self._init(starts)
        hist = []
        for t, g in zip(theta, self.gates):
            hist.append(p)
            c2 = math.cos(t) ** 2
            p = c2 * p + (1.0 - c2) * p[:, self.space.swap[g]]
        E = float(np.sum(h * p) / K)
        gvec = np.broadcast_to(h, p.shape).copy()
        grad = np.zeros(len(theta))
        for j in range(len(theta) - 1, -1, -1):
            S = self.space.swap[self.gates[j]]
            pj = hist[j]
            grad[j] = math.sin(2 * theta[j]) * np.sum(gvec * (pj[:, S] - pj)) / K
            c2 = math.cos(theta[j]) ** 2
            gvec = c2 * gvec + (1.0 - c2) * gvec[:, S]
        return E, grad


class QAOACircuit:
    """Alternating phase / mixing ansatz.

    Layers of partial swaps (the mixer of Circuit) are interleaved with phase
    layers exp(-i gamma_l phi), where phi is the penalized objective of the
    current round, shifted to start at 0 and expressed in units of the cost
    spread (so that gamma = O(1) resolves cost differences). With L layers the
    circuit is  M_L P_{L-1} ... P_1 M_1  applied to basis states: a phase
    layer before the first mixer, or after the last one, would only change
    global phases. The phase layers make the interference depend on the costs
    of the solutions; they are diagonal, so they preserve the embedded
    constraints, and they are exactly the penalized Hamiltonian that the
    lazy-cut scheme compiles anyway. Phase layers change no probability, so
    the classical (stochastic) analogue of this circuit is Circuit in
    "stochastic" mode with the same number of mixer layers.
    """

    mode = "qaoa"

    def __init__(self, space, layers: int):
        self.space = space
        P = len(space.pairs)
        self.gates = []
        for l in range(layers):
            self.gates += [("mix", g) for g in range(P)]
            if l < layers - 1:
                self.gates.append(("phase", None))
        self.n_params = len(self.gates)
        self.phi = np.zeros(space.D)

    def set_phase(self, h, cost):
        spread = float(np.std(cost)) or 1.0
        self.phi = (h - h.min()) / spread

    def _forward(self, theta, starts):
        K, D = len(starts), self.space.D
        psi = np.zeros((K, D), dtype=complex)
        psi[np.arange(K), starts] = 1.0
        for t, (kind, g) in zip(theta, self.gates):
            if kind == "mix":
                psi = math.cos(t) * psi - 1j * math.sin(t) * psi[:, self.space.swap[g]]
            else:
                psi = psi * np.exp(-1j * t * self.phi)
        return psi

    def member_distributions(self, theta, starts) -> np.ndarray:
        return np.abs(self._forward(theta, starts)) ** 2

    def distribution(self, theta, starts) -> np.ndarray:
        return self.member_distributions(theta, starts).mean(axis=0)

    def energy_and_grad(self, theta, starts, h):
        K = len(starts)
        psi = self._forward(theta, starts)
        E = float(np.sum(h * np.abs(psi) ** 2) / K)
        lam = h * psi
        grad = np.zeros(len(theta))
        for j in range(len(theta) - 1, -1, -1):
            kind, g = self.gates[j]
            if kind == "mix":
                S = self.space.swap[g]
                grad[j] = 2.0 * np.real(np.vdot(lam, -1j * psi[:, S])) / K
                c, s_ = math.cos(theta[j]), math.sin(theta[j])
                psi = c * psi + 1j * s_ * psi[:, S]
                lam = c * lam + 1j * s_ * lam[:, S]
            else:
                # dU/dgamma = -i phi U
                grad[j] = 2.0 * np.real(np.vdot(lam, -1j * self.phi * psi)) / K
                back = np.exp(1j * theta[j] * self.phi)
                psi = psi * back
                lam = lam * back
        return E, grad


def cvar_objective(circ, theta, starts, hs, alpha):
    """CVaR_alpha of the energy (mean over the lowest alpha fraction of the
    measurement distribution) and its gradient.

    With c the alpha-quantile of the energy under the current distribution,
    CVaR = c + E[min(h - c, 0)] / alpha; by the envelope theorem its gradient
    is that of E[g] with g = min(h - c, 0) / alpha, which the adjoint pass of
    the circuit computes like an expected energy.
    """
    p = circ.distribution(theta, starts)
    order = np.argsort(hs)
    cum = np.cumsum(p[order])
    k = min(int(np.searchsorted(cum, alpha - 1e-12)), len(order) - 1)
    c = float(hs[order[k]])
    g = np.minimum(hs - c, 0.0) / alpha
    e, grad = circ.energy_and_grad(theta, starts, g)
    return c + e, grad


def optimize_circuit(circ, starts, h, rng, restarts: int,
                     maxiter: int, warm_theta=None, cost=None,
                     objective: str = "mean", alpha: float = 0.1):
    """L-BFGS-B with restarts; the first restart uses warm_theta (or zeros).

    objective "mean" minimizes the expected energy; "cvar" minimizes the
    conditional value at risk of level alpha, which rewards the lowest-energy
    part of the distribution, closer to what the loop needs (Theorem 1).
    """
    if isinstance(circ, QAOACircuit):
        circ.set_phase(h, cost if cost is not None else h)
    scale = float(np.max(np.abs(h))) or 1.0
    hs = h / scale  # better conditioning; minimizers unchanged
    if objective == "cvar":
        fun = lambda th: cvar_objective(circ, th, starts, hs, alpha)
    else:
        fun = lambda th: circ.energy_and_grad(th, starts, hs)
    best = None
    for r in range(max(1, restarts)):
        if r == 0:
            x0 = np.zeros(circ.n_params) if warm_theta is None else warm_theta
        else:
            x0 = rng.uniform(-math.pi / 2, math.pi / 2, circ.n_params)
        res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, best.fun * scale


def effective_temperature(prob: np.ndarray, cost: np.ndarray, F: np.ndarray) -> float:
    """Temperature T such that the Boltzmann distribution exp(-c/T) on the
    points F that satisfy the current cuts has the same mean cost as the
    sampler's distribution restricted to F. Returns 0 if the sampler only puts
    mass on the cheapest points of F, inf if its mean cost is at least that of
    the uniform distribution on F, nan if it puts no mass on F."""
    w = prob[F]
    tot = w.sum()
    if tot <= 0:
        return math.nan
    c = cost[F]
    target = float(w @ c / tot)
    cmin, cmean = float(c.min()), float(c.mean())
    if target <= cmin + 1e-9:
        return 0.0
    if target >= cmean - 1e-9:
        return math.inf

    def mean_at(T):
        e = np.exp(-(c - cmin) / T)
        return float(e @ c / e.sum())

    lo, hi = 1e-6, 1e9           # mean_at is increasing in T
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if mean_at(mid) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def grover_round(marked: np.ndarray, shots: int, rng, lam: float = 6 / 5):
    """Idealized amplitude-amplification sampler (one round of `shots` runs).

    Marked states are the improving points (all cuts satisfied and cost below
    the incumbent): the oracle is the indicator that the scheme compiles
    anyway, objective cut included. Each run prepares the uniform
    superposition over the embedded set, applies k Grover iterations and
    measures; after k iterations the probability of a marked outcome is
    sin^2((2k+1) theta) with sin^2 theta = |marked| / D, and the outcome is
    uniform within the marked (resp. unmarked) states. Since |marked| is
    unknown, k is drawn as in Boyer-Brassard-Hoyer-Tapp: uniformly in
    {0, ..., floor(m)-1}, with m multiplied by lam after each failure (capped
    at sqrt(D)) and reset to 1 after a success. A run costs k + 1 oracle
    queries. The probability that the round produces at least one marked
    sample is computed exactly along the failure schedule.
    """
    D = len(marked)
    marked_idx = np.flatnonzero(marked)
    unmarked_idx = np.flatnonzero(~marked)
    G = len(marked_idx)
    theta = math.asin(math.sqrt(G / D)) if G else 0.0
    mmax = math.sqrt(D)

    def p_avg(m):
        ks = np.arange(max(1, int(math.floor(m))))
        return float(np.mean(np.sin((2 * ks + 1) * theta) ** 2))

    samples, queries, m = [], 0, 1.0
    for _ in range(shots):
        k = int(rng.integers(0, max(1, int(math.floor(m)))))
        queries += k + 1
        pk = math.sin((2 * k + 1) * theta) ** 2
        if G and (len(unmarked_idx) == 0 or rng.random() < pk):
            samples.append(int(rng.choice(marked_idx)))
            m = 1.0
        else:
            samples.append(int(rng.choice(unmarked_idx)))
            m = min(lam * m, mmax)
    fail, m, ps = 1.0, 1.0, []
    for _ in range(shots):
        pb = p_avg(m)
        ps.append(pb)
        fail *= 1.0 - pb
        m = min(lam * m, mmax)
    return dict(counts=np.bincount(samples, minlength=D), queries=queries,
                delta=1.0 - fail, p_shot=float(np.mean(ps)))


def amplified_round(dists: np.ndarray, marked: np.ndarray, shots: int, rng,
                    lam: float = 6 / 5):
    """Amplitude amplification on top of a state-preparation circuit.

    dists[k] is the measurement distribution of the pure state prepared from
    the k-th ensemble start (shape (K, D)). For a run on member k, with
    p_k = dists[k](marked) and sin^2 theta_k = p_k, j Grover iterations
    (oracle reflection, then reflection about the prepared state, which uses
    the circuit and its inverse) give a marked outcome with probability
    sin^2((2j+1) theta_k). Within the marked states, and within the unmarked
    ones, the outcome keeps the circuit's distribution, so the relevance of
    the variational sampler is preserved. j follows the same
    Boyer-Brassard-Hoyer-Tapp schedule as grover_round; a run costs j + 1
    oracle queries and 2j + 1 applications of the circuit. Each run uses an
    ensemble member drawn uniformly. If p_k = 0 nothing can be amplified.
    """
    K, D = dists.shape
    p_marked = dists[:, marked].sum(axis=1)
    thetas = np.arcsin(np.sqrt(np.clip(p_marked, 0.0, 1.0)))
    mmax = math.sqrt(D)
    idx_m, idx_u = np.flatnonzero(marked), np.flatnonzero(~marked)

    def draw(k, from_marked):
        idx = idx_m if from_marked else idx_u
        w = dists[k, idx]
        tot = w.sum()
        if tot <= 0:
            return int(rng.choice(idx))
        return int(idx[np.searchsorted(np.cumsum(w), rng.random() * tot)])

    def p_avg(m):
        js = np.arange(max(1, int(math.floor(m))))
        return float(np.mean(np.sin(np.outer(2 * js + 1, thetas)) ** 2))

    samples, queries, m = [], 0, 1.0
    for _ in range(shots):
        k = int(rng.integers(0, K))
        j = int(rng.integers(0, max(1, int(math.floor(m)))))
        queries += j + 1
        pk = math.sin((2 * j + 1) * thetas[k]) ** 2
        success = len(idx_m) > 0 and (len(idx_u) == 0 or rng.random() < pk)
        samples.append(draw(k, success))
        m = 1.0 if success else min(lam * m, mmax)
    fail, m, ps = 1.0, 1.0, []
    for _ in range(shots):
        pb = p_avg(m)
        ps.append(pb)
        fail *= 1.0 - pb
        m = min(lam * m, mmax)
    return dict(counts=np.bincount(samples, minlength=D), queries=queries,
                delta=1.0 - fail, p_shot=float(np.mean(ps)),
                p_pre=float(p_marked.mean()))


# ---------------------------------------------------------------------------
# Lazy-cut loop
# ---------------------------------------------------------------------------

INITS = ("lp", "rand", "mix", "inc")
SAMPLERS = ("vqe", "stoch", "bvn", "exact", "uniform", "grover", "vqeaa", "qaoa")


@dataclass
class Config:
    method: str = "lp+vqe"          # "<init>+<sampler>", or "exact", "uniform"
    mix_frac: float = 0.5           # init "mix": fraction of random starts
    inc_frac: float = 0.5           # init "inc": fraction of starts at the incumbent
    layers: int = 1
    shots: int = 1000
    restarts: int = 3
    maxiter: int = 120
    ensemble: int = 4
    max_rounds: int = 30
    stop: str = "theorem"           # "theorem" | "calibrated" | "nonew" | "at-optimum"
    R: int = 5                      # non-productive rounds for "theorem"
    delta_ref: float | None = None  # "calibrated": assumed delta (default: explore bound)
    epsilon: float = 0.05           # "calibrated": target error probability
    dynamic_N: bool = False         # "calibrated": also use the dynamic bound
    objective_cut: bool = False     # penalize c(x) >= u once an incumbent u exists
    objective: str = "mean"         # variational objective: "mean" or "cvar"
    cvar_alpha: float = 0.1         # level of the CVaR objective
    certify: bool = True            # stop when incumbent meets the LP bound
    penalty: float | None = None    # None -> n*(cmax - cmin) + 1 > Delta
    warm_params: bool = True        # reuse previous round's parameters
    explore: float = 0.0            # mix a fraction eta of uniform sampling


def parse_method(method: str):
    if method in ("exact", "uniform", "grover"):
        return None, method
    if method.startswith("boltz:"):
        if float(method.split(":", 1)[1]) <= 0:
            raise ValueError("temperature must be positive")
        return None, "boltz"
    init, sampler = method.split("+")
    if init not in INITS or sampler not in SAMPLERS:
        raise ValueError(f"unknown method {method}")
    if sampler == "bvn" and init != "lp":
        raise ValueError("bvn sampler requires lp init")
    return init, sampler


def lp_certificate_bound(lp_val: float, costs: np.ndarray) -> float:
    """Valid lower bound from the LP; rounded up when all costs are integers."""
    off = costs[~np.eye(costs.shape[0], dtype=bool)]
    if np.all(np.abs(off - np.round(off)) < 1e-9):
        return math.ceil(lp_val - 1e-6)
    return lp_val


def productive_round_bound(n: int, costs: np.ndarray, n_lazy: int | None = None) -> int:
    """N = |L| + I of Theorem 1 for the ATSP on derangements.

    |L|: canonical SECs (0 not in S, 2 <= |S| <= n-2); a cycle cover has no
    cycle of length 1 or n-1, so other sizes are never generated.
    I <= Delta <= n (cmax - cmin) for integer costs.
    """
    n_secs = n_secs_total(n) if n_lazy is None else n_lazy
    off = costs[~np.eye(n, dtype=bool)]
    return n_secs + int(math.ceil(n * (off.max() - off.min())))


def n_secs_total(n: int) -> int:
    """Canonical SECs that can be generated from cycle covers:
    subsets S with 0 not in S and 2 <= |S| <= n-2."""
    return sum(math.comb(n - 1, k) for k in range(2, n - 1))


def harmonic(m: int) -> float:
    return sum(1.0 / k for k in range(1, m + 1))


def dynamic_N(n: int, costs: np.ndarray, n_cuts: int, u: float,
              lp_bound: float, n_lazy: int | None = None) -> int:
    """Bound on the number of productive rounds still possible.

    New cuts: SECs not generated yet. Improvements: for integer costs, every
    improvement lowers the incumbent by at least one and z* >= lp_bound, so at
    most u - lp_bound of them (plus one for the first tour if u is infinite).
    For non-integer costs, the static bound on I is used.
    """
    off = costs[~np.eye(n, dtype=bool)]
    remaining_cuts = (n_secs_total(n) if n_lazy is None else n_lazy) - n_cuts
    if np.all(np.abs(off - np.round(off)) < 1e-9):
        top = u if u < math.inf else float(np.sort(off)[-n:].sum())
        improvements = int(max(0, top - lp_bound)) + (1 if u == math.inf else 0)
    else:
        improvements = int(math.ceil(n * (off.max() - off.min())))
    return remaining_cuts + improvements


def calibrated_R(N: int, delta: float, eps: float) -> int:
    """Smallest R with (N+1) exp(-delta R) <= eps (Theorem 1b)."""
    if delta <= 0:
        return 10 ** 9
    return int(math.ceil(math.log((N + 1) / eps) / delta))


@dataclass
class RunResult:
    rounds: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def run(space: DerangementSpace, cfg: Config, seed: int, problem=None) -> RunResult:
    rng = np.random.default_rng(seed)
    init, sampler = parse_method(cfg.method)
    n, costs = space.n, space.costs
    problem = problem if problem is not None else ATSP(space)
    z_opt, _ = problem.optimum()
    n_lazy = problem.n_lazy_total()
    M = cfg.penalty if cfg.penalty is not None else problem.default_penalty()

    cuts: list[frozenset] = []
    cut_set: set[frozenset] = set()
    nviol = np.zeros(space.D, dtype=np.int32)    # number of violated cuts
    u, inc = math.inf, None
    inc_idx = None
    theta = None
    nonprod, stop_reason = 0, "max_rounds"
    N_bound = problem.productive_round_bound(n_lazy)
    shots_per_round = 1 if sampler == "exact" else cfg.shots
    delta_ref = cfg.delta_ref
    if delta_ref is None and cfg.explore > 0:
        # Guaranteed by uniform exploration whenever an improving point exists.
        delta_ref = 1.0 - (1.0 - cfg.explore / space.D) ** shots_per_round
    R_cal = calibrated_R(N_bound, delta_ref, cfg.epsilon) if delta_ref else None
    if cfg.stop == "calibrated" and R_cal is None and sampler != "exact":
        raise ValueError("stop='calibrated' needs delta_ref or explore > 0")
    # Dynamic rule: at the start of the k-th streak, R_k is computed from the
    # remaining bound N_k with eps / H_{N_0+1}; the union bound then sums to
    # at most eps (see the docstring of dynamic_N and the README).
    H0 = harmonic(N_bound + 1)
    R_cur = R_cal
    # With an exact oracle a non-productive round certifies optimality.
    exact_oracle = sampler == "exact"
    total_shots, first_opt_round, samples_at_opt, cuts_at_opt = 0, None, None, None
    paths_at_opt = None
    total_queries, queries_at_opt = 0, None
    circ = None
    if sampler in ("vqe", "stoch", "vqeaa"):
        circ = Circuit(space, cfg.layers, "stochastic" if sampler == "stoch" else "quantum")
    elif sampler == "qaoa":
        circ = QAOACircuit(space, cfg.layers)
    res = RunResult()
    t0 = time.time()

    for t in range(cfg.max_rounds):
        lp_val, X = problem.solve_lp(cuts)
        lp_fractional = bool(np.any((X > 1e-6) & (X < 1 - 1e-6)))
        if cfg.certify and u <= problem.certificate_bound(lp_val) + 1e-6:
            stop_reason = "certified"
            break

        if (cfg.stop == "calibrated" and cfg.dynamic_N and nonprod == 0
                and delta_ref):
            # min of the static and dynamic rules, each at eps/2: the error
            # probabilities add up to at most eps.
            Nk = problem.dynamic_N(len(cuts), u, problem.certificate_bound(lp_val),
                                   n_lazy)
            R_cur = min(calibrated_R(N_bound, delta_ref, cfg.epsilon / 2),
                        calibrated_R(Nk, delta_ref, cfg.epsilon / (2 * H0)))

        F = nviol == 0
        F0 = F                       # points satisfying the generated cuts
        cmin_F0 = space.cost[F0].min()
        # ground states of the current integer master (cheapest points of F0):
        # the exact oracle always separates one of them
        master_ground = F0 & (space.cost <= cmin_F0 + 1e-9)
        h = space.cost + M * nviol
        improving = F & (space.cost < u - 1e-9)
        if cfg.objective_cut and u < math.inf:
            # Objective cut c(x) <= u - 1 (integer costs), i.e. c(x) < u: a
            # valid inequality for every solution better than the incumbent.
            # Its penalty makes the points that satisfy all cuts exactly the
            # improving points, so minimizing <H> raises delta directly.
            h = h + M * (space.cost >= u - 1e-9)
            F = improving               # F_t now includes the objective cut

        # ---- sampler: distribution over basis states --------------------
        comps = problem.lp_structure(X) if init in ("lp", "mix") else None
        if sampler in ("vqe", "stoch", "vqeaa", "qaoa"):
            if init == "inc":
                # Part of the ensemble starts at the incumbent: with the
                # objective cut, the incumbent is penalized and the circuit is
                # pushed towards cheaper neighbours (a local search around
                # it). Before any incumbent exists, all starts are random.
                n_inc = int(round(cfg.inc_frac * cfg.ensemble)) if inc_idx is not None else 0
                starts = [inc_idx] * n_inc + list(
                    rng.integers(0, space.D, size=cfg.ensemble - n_inc))
                n_rand = cfg.ensemble
            elif init == "lp":
                n_rand = 0
            elif init == "mix":
                n_rand = int(round(cfg.mix_frac * cfg.ensemble))
            else:
                n_rand = cfg.ensemble
            if init != "inc":
                starts = list(rng.integers(0, space.D, size=n_rand))
            if n_rand < cfg.ensemble:
                starts += problem.lp_starts(comps, cfg.ensemble - n_rand, rng)
            warm = theta if (cfg.warm_params and theta is not None) else None
            theta, _ = optimize_circuit(circ, starts, h, rng, cfg.restarts,
                                        cfg.maxiter, warm, space.cost,
                                        cfg.objective, cfg.cvar_alpha)
            if sampler == "vqeaa":
                members = circ.member_distributions(theta, starts)
                g = amplified_round(members, improving, cfg.shots, rng)
                prob = None
            else:
                prob = circ.distribution(theta, starts)
        elif sampler == "bvn":
            prob = problem.lp_distribution(comps)
        elif sampler == "exact":
            hmin = h.min()
            prob = (h <= hmin + 1e-9).astype(float)
        elif sampler == "grover":
            g = grover_round(improving, cfg.shots, rng)
            prob = None
        elif sampler == "boltz":
            # Exact Boltzmann distribution of the penalized objective at
            # temperature T: uniform sampling as T -> infinity, the exact
            # oracle as T -> 0. Full support, so Assumption 3 always holds.
            T = float(cfg.method.split(":", 1)[1])
            prob = np.exp(-(h - h.min()) / T)
        else:  # uniform
            prob = np.full(space.D, 1.0 / space.D)
        if prob is not None:
            prob = np.clip(prob, 0, None)
            prob /= prob.sum()
        prob_sampler = prob          # the sampler's own distribution
        if cfg.explore > 0 and sampler not in ("exact", "grover", "vqeaa"):
            # (the exact oracle is the delta = 1 reference: never mixed)
            # Uniform exploration guarantees Assumption 3 with
            # delta >= 1 - (1 - eta/D)^shots whenever an improving point exists.
            prob = (1.0 - cfg.explore) * prob + cfg.explore / space.D

        # ---- exact diagnostics (Theorem 1) ------------------------------
        shots = shots_per_round
        ground = h <= h.min() + 1e-9
        if sampler in ("grover", "vqeaa"):
            # adaptive schedule: per-shot quantities are averages along the
            # failure schedule; delta_t is exact (see grover_round)
            p_prod = p_prod_s = g["p_shot"]
            delta_t = delta_s = g["delta"]
            p_gs = p_gs_s = p_F = math.nan
        else:
            p_prod = float(prob[improving].sum())
            delta_t = 1.0 - (1.0 - p_prod) ** shots
            p_gs = float(prob[ground].sum())
            p_F = float(prob[F].sum())
            # Same quantities for the sampler alone, before uniform exploration:
            # this is what reveals a collapsed circuit when --explore is used.
            p_prod_s = float(prob_sampler[improving].sum())
            delta_s = 1.0 - (1.0 - p_prod_s) ** shots
            p_gs_s = float(prob_sampler[ground].sum())
        improving_exists = bool(improving.any())
        explore_floor = (1.0 - (1.0 - cfg.explore / space.D) ** shots
                         if (cfg.explore > 0 and improving_exists
                             and sampler != "exact") else 0.0)
        inc_was_opt = u <= z_opt + 1e-9
        has_incumbent = u < math.inf

        # ---- sample, separate, update -----------------------------------
        counts = (g["counts"] if sampler in ("grover", "vqeaa")
                  else rng.multinomial(shots, prob))
        sampled = np.flatnonzero(counts)
        productive = bool(np.any(improving[sampled]))
        new_cuts = 0
        relevant_cuts = 0
        # quality of the separated points: cost percentile within F0 of the
        # sampled infeasible points that satisfy the current cuts (0 = cheapest)
        sorted_F0 = np.sort(space.cost[F0])
        sep_ranks = [np.searchsorted(sorted_F0, space.cost[i], side="left") / len(sorted_F0)
                     for i in sampled if F0[i] and not problem.feasible[i]]
        for idx in sampled:
            if problem.feasible[idx]:
                if space.cost[idx] < u:
                    u, inc = float(space.cost[idx]), space.perms[idx].copy()
                    inc_idx = int(idx)
            else:
                for S in problem.separate(space.perms[idx]):
                    if S not in cut_set:
                        cut_set.add(S)
                        cuts.append(S)
                        viol = problem.violation(S)
                        # relevant: removes a ground state of the master, as
                        # every cut of the exact oracle does
                        relevant_cuts += bool(np.any(viol & master_ground))
                        nviol += viol
                        new_cuts += 1

        total_shots += shots
        total_queries += g["queries"] if sampler in ("grover", "vqeaa") else shots
        if first_opt_round is None and u <= z_opt + 1e-9:
            # number of rounds (1-based) needed to reach the optimum
            first_opt_round, samples_at_opt, cuts_at_opt = t + 1, total_shots, len(cuts)
            paths_at_opt = sum(1 for c in cuts if c[0] == "path")
            queries_at_opt = total_queries

        res.rounds.append(dict(
            round=t, n_cuts=len(cuts), new_cuts=new_cuts, lp_bound=lp_val,
            n_path_cuts=sum(1 for c in cuts if c[0] == "path"),
            queries=total_queries,
            p_improve_pre_aa=g["p_pre"] if sampler == "vqeaa" else math.nan,
            lp_fractional=lp_fractional, incumbent=u, z_opt=z_opt,
            incumbent_optimal_before=inc_was_opt, has_incumbent_before=has_incumbent,
            p_ground=p_gs, p_F=p_F, delta_sampler=delta_s, p_ground_sampler=p_gs_s,
            explore_floor=explore_floor, improving_exists=improving_exists,
            p_improve_shot=p_prod, delta_t=delta_t, productive=productive,
            distinct_samples=len(sampled),
            relevant_cuts=relevant_cuts,
            sep_rank=float(np.mean(sep_ranks)) if sep_ranks else math.nan,
            T_eff=(effective_temperature(prob_sampler, space.cost, F0)
                   if prob_sampler is not None else math.nan),
            R_current=R_cur if R_cur is not None else math.nan))

        nonprod = 0 if productive else nonprod + 1
        if cfg.stop == "at-optimum" and u <= z_opt + 1e-9:
            stop_reason = "at_optimum"   # evaluation only: uses the known z*
            break
        if exact_oracle and cfg.stop in ("theorem", "calibrated") and nonprod >= 1:
            stop_reason = "exact_certified"
            break
        if cfg.stop == "theorem" and nonprod >= cfg.R:
            stop_reason = "theorem_R"
            break
        if cfg.stop == "calibrated" and nonprod >= R_cur:
            stop_reason = "calibrated_R"
            break
        if cfg.stop == "nonew" and new_cuts == 0:
            stop_reason = "no_new_cut"
            break
    # Final bound with every generated cut: certification is a property of
    # the final state, independent of the reason for stopping.
    lp_val, _ = problem.solve_lp(cuts)
    final_bound = problem.certificate_bound(lp_val)
    if stop_reason == "max_rounds" and cfg.certify and u <= final_bound + 1e-6:
        stop_reason = "certified"

    # delta over rounds that matter for Theorem 1: an incumbent exists and is
    # not optimal (rounds without incumbent have delta ~ 1 trivially).
    rel = [r for r in res.rounds
           if r["has_incumbent_before"] and not r["incumbent_optimal_before"]]
    nonopt = [r["delta_t"] for r in rel]
    nonopt_s = [r["delta_sampler"] for r in rel]
    res.summary = dict(
        method=cfg.method, n=n, z_opt=z_opt, incumbent=u,
        found_tour=inc is not None, optimal=u <= z_opt + 1e-9,
        gap=(u - z_opt) / z_opt if inc is not None else math.nan,
        rounds=len(res.rounds), n_cuts=len(cuts), stop=stop_reason,
        certified=bool(u <= final_bound + 1e-6),
        final_lp_bound=lp_val, final_bound=final_bound,
        min_delta_nonopt=min(nonopt) if nonopt else math.nan,
        median_delta_nonopt=float(np.median(nonopt)) if nonopt else math.nan,
        rounds_nonopt=len(nonopt),
        median_delta_sampler_nonopt=float(np.median(nonopt_s)) if nonopt_s else math.nan,
        # collapse = the sampler itself (without exploration) proposes no
        # improving point although one exists
        frac_collapsed=(sum(d < 1e-3 for d in nonopt_s) / len(nonopt_s)) if nonopt_s else math.nan,
        frac_high_delta=(sum(d >= 0.5 for d in nonopt_s) / len(nonopt_s)) if nonopt_s else math.nan,
        relevant_cut_frac=(sum(r["relevant_cuts"] for r in res.rounds)
                           / max(1, sum(r["new_cuts"] for r in res.rounds))),
        mean_sep_rank=(float(np.nanmean([r["sep_rank"] for r in res.rounds]))
                       if any(not math.isnan(r["sep_rank"]) for r in res.rounds)
                       else math.nan),
        median_T_eff=(float(np.median([r["T_eff"] for r in res.rounds
                                       if not math.isnan(r["T_eff"])]))
                      if any(not math.isnan(r["T_eff"]) for r in res.rounds)
                      else math.nan),
        N_bound=N_bound, R_calibrated=R_cal if R_cal is not None else math.nan,
        R_last=R_cur if R_cur is not None else math.nan,
        first_opt_round=first_opt_round if first_opt_round is not None else math.nan,
        samples_at_opt=samples_at_opt if samples_at_opt is not None else math.nan,
        cuts_at_opt=cuts_at_opt if cuts_at_opt is not None else math.nan,
        path_cuts_at_opt=paths_at_opt if paths_at_opt is not None else math.nan,
        n_path_cuts=sum(1 for c in cuts if c[0] == "path"),
        problem=problem.name,
        total_samples=total_shots,
        total_queries=total_queries,
        queries_at_opt=queries_at_opt if queries_at_opt is not None else math.nan,
        lp_fractional_rounds=sum(r["lp_fractional"] for r in res.rounds),
        seconds=time.time() - t0, M=M)
    return res
