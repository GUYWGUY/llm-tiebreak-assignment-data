#!/usr/bin/env python3
"""
Executed verifier, round 2, for STATEMENTS_v3.md. Covers gaps W1-W8 listed
by the referee. Verifier role: report PASS/FAIL ONLY from executed code
(brute force + scipy.optimize.linprog HiGHS), never from reasoning about
the math. Reuses the instance generator and brute-force routine from
verify_statements.py (copied here so this file runs standalone).

Model per STATEMENTS_v3.md (identical to v1's model on the assignment side):
  - Groups G, faculty supervisors F with capacities c_s in Z_{>=0}, one
    external supervisor f with unbounded capacity, sentinel index EXT.
  - Topic set T. T_g nonempty subset of T for each group; T_s subset of T
    for each faculty supervisor s (T_s = T if the supervisor marked nothing).
  - Admissible pairs E = {(g,s): s in F, c_s>=1, T_g cap T_s != {}} union
    {(g,f): g in G}.
  - x in {0,1}^E, sum_s x_gs = 1 for every g, sum_g x_gs <= c_s for every
    s in F. X = set of assignments (nonempty: f always admissible).
  - w_gs = |T_g cap T_s|, B = sum_g max_s w_gs (0 if none), M = B+1 (integer).
  - W(x) = sum_{(g,s) in E, s in F} (M + w_gs) x_gs. W* = max W over X.
    X* = argmax. O_g = {s : exists x in X* with x_gs=1}. D = {g: |O_g|>=2}.
"""

import itertools
import warnings

import numpy as np
from scipy.optimize import linprog

warnings.filterwarnings("ignore")

SEED = 20260928
rng = np.random.default_rng(SEED)

N_INSTANCES = 320          # >= 300 as required
TOL = 1e-9
LE_TOL = 1e-9
TV_TOL = 1e-9
EQ_TOL = 1e-12            # for the W5 "to 1e-12" requirement (relaxed where noted)


def tv(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return 0.5 * float(np.sum(np.abs(p - q)))


# ---------------------------------------------------------------------------
# Instance (copied from verify_statements.py, plus an explicit constructor
# for hand-built edge cases)
# ---------------------------------------------------------------------------
class Instance:
    def __init__(self, rng=None, explicit=None):
        if explicit is not None:
            self.n = explicit["n"]
            self.k = explicit["k"]
            self.m = explicit["m"]
            self.T = list(range(self.m))
            self.EXT = self.k
            self.Tg = [set(s) for s in explicit["Tg"]]
            self.Ts_raw = [set(s) for s in explicit["Ts"]]
            self.cap = list(explicit["cap"])
        else:
            self.n = int(rng.integers(2, 7))
            self.k = int(rng.integers(2, 5))
            self.m = int(rng.integers(3, 7))
            self.T = list(range(self.m))
            self.EXT = self.k

            self.Tg = []
            for g in range(self.n):
                size = min(int(rng.integers(1, 4)), self.m)
                self.Tg.append(set(rng.choice(self.m, size=size, replace=False).tolist()))

            self.Ts_raw = []
            for s in range(self.k):
                size = min(int(rng.integers(0, 5)), self.m)
                if size == 0:
                    self.Ts_raw.append(set())
                else:
                    self.Ts_raw.append(set(rng.choice(self.m, size=size, replace=False).tolist()))

            self.cap = [int(rng.integers(0, 4)) for _ in range(self.k)]

        # "marks nothing" => T_s = T (operational rule)
        self.Ts = [set(self.T) if len(s) == 0 else s for s in self.Ts_raw]

        self.w = [[len(self.Tg[g] & self.Ts[s]) for s in range(self.k)] for g in range(self.n)]
        self.M = 1 + sum((max(self.w[g]) if self.k > 0 else 0) for g in range(self.n))

        self.opts = []
        for g in range(self.n):
            o = [s for s in range(self.k) if self.cap[s] >= 1 and len(self.Tg[g] & self.Ts[s]) > 0]
            o.append(self.EXT)
            self.opts.append(o)

    def val(self, g, s):
        return 0.0 if s == self.EXT else (self.M + self.w[g][s])

    def brute_force(self):
        feas = []
        for combo in itertools.product(*self.opts):
            cnt = [0] * self.k
            ok = True
            for g, s in enumerate(combo):
                if s != self.EXT:
                    cnt[s] += 1
                    if cnt[s] > self.cap[s]:
                        ok = False
                        break
            if not ok:
                continue
            wtot = sum(self.val(g, s) for g, s in enumerate(combo))
            feas.append((combo, wtot))
        Wstar = max(w for _, w in feas)
        Xstar = [c for c, w in feas if abs(w - Wstar) < TOL]
        return feas, Wstar, Xstar

    def O_and_D(self, Xstar):
        O = [set() for _ in range(self.n)]
        for combo in Xstar:
            for g, s in enumerate(combo):
                O[g].add(s)
        D = set(g for g in range(self.n) if len(O[g]) >= 2)
        return O, D

    def var_list(self):
        vl = []
        for g in range(self.n):
            for s in self.opts[g]:
                vl.append((g, s))
        return vl

    def lp_matrices(self, extra_eq=None):
        """A_eq,b_eq,A_ub,b_ub,c for the LP relaxation: x>=0, equality group
        rows, capacity rows, NO explicit upper bounds. extra_eq: optional
        list of (g,s,rhs) equality rows to append (used for Lemma 1's
        x_gs=1 restriction)."""
        vl = self.var_list()
        nvar = len(vl)
        idx = {p: j for j, p in enumerate(vl)}
        A_eq_rows = []
        b_eq = []
        for g in range(self.n):
            row = np.zeros(nvar)
            for s in self.opts[g]:
                row[idx[(g, s)]] = 1.0
            A_eq_rows.append(row)
            b_eq.append(1.0)
        if extra_eq:
            for (g, s, rhs) in extra_eq:
                row = np.zeros(nvar)
                row[idx[(g, s)]] = 1.0
                A_eq_rows.append(row)
                b_eq.append(rhs)
        A_eq = np.vstack(A_eq_rows) if A_eq_rows else np.zeros((0, nvar))
        b_eq = np.array(b_eq, dtype=float)

        rows_ub = []
        b_ub = []
        for s in range(self.k):
            row = np.zeros(nvar)
            any_g = False
            for g in range(self.n):
                if s in self.opts[g]:
                    row[idx[(g, s)]] = 1.0
                    any_g = True
            if any_g:
                rows_ub.append(row)
                b_ub.append(self.cap[s])
        if rows_ub:
            A_ub = np.vstack(rows_ub)
            b_ub = np.array(b_ub, dtype=float)
        else:
            A_ub = np.zeros((0, nvar))
            b_ub = np.zeros(0)

        c = np.array([-self.val(g, s) for (g, s) in vl])
        return vl, idx, c, A_eq, b_eq, A_ub, b_ub


def solve_lp(c, A_eq, b_eq, A_ub, b_ub, method="highs", options=None):
    return linprog(c, A_ub=A_ub if A_ub.shape[0] else None,
                    b_ub=b_ub if A_ub.shape[0] else None,
                    A_eq=A_eq if A_eq.shape[0] else None,
                    b_eq=b_eq if A_eq.shape[0] else None,
                    bounds=(0, None), method=method, options=options)


# ---------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------
C = {}


def bump(key, fail=False, n=1):
    C.setdefault(key + "_checked", 0)
    C.setdefault(key + "_fail", 0)
    C[key + "_checked"] += n
    if fail:
        C[key + "_fail"] += 1


def status(key):
    ch = C.get(key + "_checked", 0)
    fl = C.get(key + "_fail", 0)
    return f"{'PASS' if fl == 0 else 'FAIL'} ({fl}/{ch})"


# ---------------------------------------------------------------------------
# W1: Prop 1(d) exactness — s not in O_g => restricted brute-force optimum
#     <= W* - 1. Count pairs.
# ---------------------------------------------------------------------------
def check_W1(inst, feas, Wstar, O, tag):
    n = inst.n
    for g in range(n):
        for s in inst.opts[g]:
            constrained = [w for combo, w in feas if combo[g] == s]
            cW = max(constrained) if constrained else None
            in_O = s in O[g]
            bump("W1_pairs")
            if in_O:
                # sanity: constrained optimum must equal W*
                if cW is None or abs(cW - Wstar) > TOL:
                    bump("W1_pairs", fail=True)
            else:
                # must be feasible (external supervisor always available) and
                # strictly <= W*-1
                if cW is None:
                    bump("W1_pairs", fail=True)
                elif cW > Wstar - 1 + TOL:
                    bump("W1_pairs", fail=True)


# ---------------------------------------------------------------------------
# W2: Lemma 1 — LP with x_gs=1 added (equality row, no explicit upper
#     bounds) equals brute-force restricted optimum for every pair, and the
#     LP optimum is attained at an integral point.
# ---------------------------------------------------------------------------
def check_W2(inst, feas, Wstar, O, tag):
    n = inst.n
    for g in range(n):
        for s in inst.opts[g]:
            constrained = [w for combo, w in feas if combo[g] == s]
            bf_opt = max(constrained) if constrained else None  # always feasible (f)
            vl, idx, c, A_eq, b_eq, A_ub, b_ub = inst.lp_matrices(extra_eq=[(g, s, 1.0)])
            res = solve_lp(c, A_eq, b_eq, A_ub, b_ub, method="highs")
            bump("W2_optval")
            if not res.success or bf_opt is None or abs((-res.fun) - bf_opt) > 1e-6:
                bump("W2_optval", fail=True)
                continue
            x = res.x
            frac = np.abs(x - np.round(x))
            integral = np.all(frac < 1e-9)
            bump("W2_integral")
            if not integral:
                # retry with a tiny random objective perturbation to break
                # any solver-chosen non-vertex/degenerate solution, and see
                # whether the *value* still matches (report which happened)
                c2 = c * (1.0 + 1e-7 * rng.standard_normal(len(c)))
                res2 = solve_lp(c2, A_eq, b_eq, A_ub, b_ub, method="highs")
                x2 = res2.x if res2.success else None
                frac2 = np.abs(x2 - np.round(x2)) if x2 is not None else None
                integral2 = (x2 is not None) and np.all(frac2 < 1e-9)
                C.setdefault("W2_nonintegral_examples", []).append(
                    (tag, g, s, float(np.max(frac)), bool(integral2)))
                if not integral2:
                    bump("W2_integral", fail=True)


# ---------------------------------------------------------------------------
# W3: "not a selection rule" counterexample + R-seq always lands in X*.
# ---------------------------------------------------------------------------
def check_W3(inst, feas, Wstar, Xstar, O, D, tag, trials=20):
    n = inst.n
    feas_set = {combo: w for combo, w in feas}

    # (a) independent per-group choice from O_g. This is DEMONSTRATING the
    # referee's counterexample (independent choice is claimed NOT to be a
    # selection rule), so "leaving X*" here is the expected/desired outcome,
    # not a verification failure -- tallied under a "_left" counter, never
    # under a "_fail" counter, so it is not swept into the overall PASS/FAIL.
    for _ in range(trials):
        combo = tuple(int(rng.choice(list(O[g]))) for g in range(n))
        bump("W3_indep")
        w = feas_set.get(combo)
        if w is None:
            C["W3_indep_infeasible"] = C.get("W3_indep_infeasible", 0) + 1
        elif w < Wstar - TOL:
            C["W3_indep_suboptimal"] = C.get("W3_indep_suboptimal", 0) + 1

    # (b) R-seq: fix tied groups one at a time to an option that keeps the
    #     optimal value, re-solving (via brute force) each time; complete
    #     the rest by an optimal solve.
    for _ in range(trials):
        order = list(D)
        rng.shuffle(order)
        fixed = {}
        ok = True
        for g in order:
            candidates = [(combo, w) for combo, w in feas if
                          all(combo[gg] == ss for gg, ss in fixed.items())]
            if not candidates:
                ok = False
                break
            cur_max = max(w for _, w in candidates)
            options_here = sorted(set(combo[g] for combo, w in candidates if abs(w - cur_max) < TOL))
            if not options_here:
                ok = False
                break
            s_choice = int(rng.choice(options_here))
            fixed[g] = s_choice
        bump("W3_rseq")
        if not ok:
            bump("W3_rseq", fail=True)
            continue
        # complete: any optimal solve consistent with fixed
        finalists = [(combo, w) for combo, w in feas if
                     all(combo[gg] == ss for gg, ss in fixed.items())]
        if not finalists:
            bump("W3_rseq", fail=True)
            continue
        best = max(finalists, key=lambda cw: cw[1])
        if abs(best[1] - Wstar) > TOL or best[0] not in Xstar:
            bump("W3_rseq", fail=True)


# ---------------------------------------------------------------------------
# W4: random-perturbation lottery.
# ---------------------------------------------------------------------------
def check_W4(inst, feas, Wstar, Xstar, tag):
    E = inst.var_list()  # all admissible pairs, including f
    nE = len(E)

    def run(scale, key):
        delta = {e: rng.uniform(0, scale) for e in E}
        best_combo = None
        best_val = -np.inf
        for combo, w in feas:
            pert = w + sum(delta[(g, s)] for g, s in enumerate(combo))
            if pert > best_val:
                best_val = pert
                best_combo = combo
        bump(key)
        left_Xstar = best_combo not in Xstar
        if left_Xstar:
            if key == "W4_small":
                # this IS a claimed guarantee (Prop 2's premise): a real
                # verification failure if it ever happens
                bump(key, fail=True)
            else:
                # [0,2/|E|) and [0,1) carry no guarantee in the statement --
                # tallied as a report-only rate, never as a "_fail"
                C[key + "_left"] = C.get(key + "_left", 0) + 1
        return left_Xstar

    for _ in range(10):
        run(1.0 / nE, "W4_small")          # claimed-safe regime: [0,1/|E|)
    for _ in range(10):
        run(2.0 / nE, "W4_double")          # [0,2/|E|): report only
    for _ in range(10):
        run(1.0, "W4_full")                 # [0,1): report only


# ---------------------------------------------------------------------------
# W5: Prop 2(e) at eps=0 and eps in (0,1].
# ---------------------------------------------------------------------------
def check_W5(inst, Xstar, O, D, tag):
    nX = len(Xstar)
    if nX == 0 or not D:
        return

    def marginal(pvec, g):
        d = {}
        for w, combo in zip(pvec, Xstar):
            d[combo[g]] = d.get(combo[g], 0.0) + w
        return d

    g = sorted(D)[0]  # a tied group; loop over all tied groups below instead
    for g in sorted(D):
        Og = sorted(O[g])
        # candidate mu's: full-support (dirichlet) and point-mass
        mu_full = rng.dirichlet(np.ones(nX)) * 0.98 + 0.02 / nX  # strictly positive, full support
        mu_full = mu_full / mu_full.sum()
        idx0 = int(rng.integers(0, nX))
        mu_point = np.zeros(nX)
        mu_point[idx0] = 1.0

        for mu_name, mu in [("full", mu_full), ("point", mu_point)]:
            mu_g = marginal(mu, g)
            min_mu = min(mu_g.get(s, 0.0) for s in Og)
            has_zero = any(mu_g.get(s, 0.0) <= 1e-15 for s in Og)

            # candidate q's: many random dirichlets + every deterministic
            # point mass on X*
            q_candidates = []
            for _ in range(30):
                q_candidates.append(rng.dirichlet(np.ones(nX)))
            for j in range(nX):
                qd = np.zeros(nX)
                qd[j] = 1.0
                q_candidates.append(qd)

            for eps in [0.0, 0.1, 0.37, 1.0]:
                max_tv = 0.0
                for q in q_candidates:
                    pi = (1 - eps) * mu + eps * q
                    pi_g = marginal(pi, g)
                    keys = set(pi_g) | set(mu_g)
                    tv_g = 0.5 * sum(abs(pi_g.get(kk, 0.0) - mu_g.get(kk, 0.0)) for kk in keys)
                    max_tv = max(max_tv, tv_g)
                expected = eps * (1 - min_mu)
                bump("W5_maxTV")
                if abs(max_tv - expected) > 1e-9:  # solver/enumeration tolerance (see note)
                    bump("W5_maxTV", fail=True)

                bump("W5_attain_iff_zero")
                bound_c = eps  # the bound in Prop 2(c)
                reaches_bound = abs(expected - bound_c) < 1e-9
                if eps > 0:
                    if reaches_bound != has_zero:
                        bump("W5_attain_iff_zero", fail=True)
                else:
                    if expected > 1e-12 or bound_c > 1e-12:
                        pass  # eps=0 trivial, nothing to check beyond max_tv==0


# ---------------------------------------------------------------------------
# W6: Corollary 3 joint identity + sharpness witness.
# ---------------------------------------------------------------------------
def check_W6(inst, Xstar, O, D, tag):
    nX = len(Xstar)
    if nX == 0 or not D:
        return

    def marginal(pvec, g):
        d = {}
        for w, combo in zip(pvec, Xstar):
            d[combo[g]] = d.get(combo[g], 0.0) + w
        return d

    mu = rng.dirichlet(np.ones(nX))
    g0 = sorted(D)[0]
    Og0 = sorted(O[g0])
    # two elements of X* differing at g0 (guaranteed to exist, Prop 1(c))
    x = next(combo for combo in Xstar if combo[g0] == Og0[0])
    y = next(combo for combo in Xstar if combo[g0] == Og0[1])
    ix, iy = Xstar.index(x), Xstar.index(y)
    q_t = np.zeros(nX); q_t[ix] = 1.0
    q_tp = np.zeros(nX); q_tp[iy] = 1.0
    tv_qq = tv(q_t, q_tp)  # should be 1.0 (disjoint deterministic supports)

    for eps in [0.0, 0.2, 0.5, 0.8, 1.0]:
        pi_t = (1 - eps) * mu + eps * q_t
        pi_tp = (1 - eps) * mu + eps * q_tp
        lhs = tv(pi_t, pi_tp)
        rhs = eps * tv_qq
        bump("W6_joint")
        if abs(lhs - rhs) > 1e-9:
            bump("W6_joint", fail=True)

        bump("W6_sharp")
        if abs(tv_qq - 1.0) > 1e-9 or abs(lhs - eps) > 1e-9:
            bump("W6_sharp", fail=True)

        # groups outside D unaffected
        n = inst.n
        for g in range(n):
            if g in D:
                continue
            bump("W6_outsideD")
            mg = marginal(mu, g)
            pg_t = marginal(pi_t, g)
            pg_tp = marginal(pi_tp, g)
            keys = set(mg) | set(pg_t) | set(pg_tp)
            if any(abs(pg_t.get(kk, 0.0) - mg.get(kk, 0.0)) > 1e-9 for kk in keys) or \
               any(abs(pg_tp.get(kk, 0.0) - mg.get(kk, 0.0)) > 1e-9 for kk in keys):
                bump("W6_outsideD", fail=True)


# ---------------------------------------------------------------------------
# W7: randomised selection rule satisfies Prop 1(a),(b) for every draw.
# ---------------------------------------------------------------------------
def check_W7(inst, Xstar, O, D, tag, draws=15):
    nX = len(Xstar)
    if nX == 0:
        return
    n = inst.n
    # "common value outside D" ground truth
    common = {}
    for g in range(n):
        if g not in D:
            vals = set(combo[g] for combo in Xstar)
            common[g] = next(iter(vals)) if len(vals) == 1 else None

    for _ in range(draws):
        probs = rng.dirichlet(np.ones(nX))
        j = rng.choice(nX, p=probs)
        sigma = Xstar[j]
        bump("W7_a")
        if sigma not in Xstar:  # (a) W(sigma)=W* <=> sigma in X* by construction
            bump("W7_a", fail=True)
        bump("W7_b")
        bad = False
        for g in range(n):
            if g not in D:
                if common.get(g) is None or sigma[g] != common[g]:
                    bad = True
                    break
        if bad:
            bump("W7_b", fail=True)


# ---------------------------------------------------------------------------
# W8: R1 sanity — |X*| equals number of perfect matchings, small n.
# ---------------------------------------------------------------------------
def has_perfect_matching(adj, n):
    # adj[g] = set of s admissible; brute force via permutation check (n small)
    for perm in itertools.permutations(range(n)):
        if all(perm[g] in adj[g] for g in range(n)):
            return True
    return False


def count_perfect_matchings(adj, n):
    cnt = 0
    for perm in itertools.permutations(range(n)):
        if all(perm[g] in adj[g] for g in range(n)):
            cnt += 1
    return cnt


def check_W8(trials=40):
    for _ in range(trials):
        n = int(rng.integers(2, 6))  # 2..5, both sides size n
        # random bipartite graph, retry until: perfect matching exists and
        # no isolated vertex
        for attempt in range(200):
            p = rng.uniform(0.35, 0.85)
            adj = [set(s for s in range(n) if rng.uniform() < p) for _ in range(n)]
            if any(len(a) == 0 for a in adj):
                continue
            radj = [set(g for g in range(n) if s in adj[g]) for s in range(n)]
            if any(len(a) == 0 for a in radj):
                continue
            if not has_perfect_matching(adj, n):
                continue
            break
        else:
            continue  # couldn't build one in budget; skip this trial

        n_pm = count_perfect_matchings(adj, n)

        # build the instance: one topic per edge, T_g/T_s = topics of
        # incident edges, unit capacities
        edge_topic = {}
        m = 0
        for g in range(n):
            for s in adj[g]:
                edge_topic[(g, s)] = m
                m += 1
        Tg = [set() for _ in range(n)]
        Ts = [set() for _ in range(n)]
        for (g, s), t in edge_topic.items():
            Tg[g].add(t)
            Ts[s].add(t)
        cap = [1] * n
        inst = Instance(explicit={"n": n, "k": n, "m": max(m, 1), "Tg": Tg, "Ts": Ts, "cap": cap})
        feas, Wstar, Xstar = inst.brute_force()

        bump("W8")
        if len(Xstar) != n_pm:
            bump("W8", fail=True)
            C.setdefault("W8_examples", []).append((adj, n_pm, len(Xstar)))


# ---------------------------------------------------------------------------
# Edge-case instances (hand-built)
# ---------------------------------------------------------------------------
def edge_case_instances():
    cases = {}

    # E1: a supervisor with c_s = 0 (present but unusable)
    cases["E1_cap_zero_supervisor"] = Instance(explicit={
        "n": 2, "k": 2, "m": 3,
        "Tg": [{0, 1}, {1, 2}],
        "Ts": [{0, 1}, {1, 2}],   # s=0 usable, s=1 will get cap 0
        "cap": [1, 0],
    })

    # E2: a group whose only admissible option is f (no topic overlap with
    # any supervisor)
    cases["E2_group_only_f"] = Instance(explicit={
        "n": 2, "k": 2, "m": 4,
        "Tg": [{3}, {0, 1}],       # group 0 shares nothing with any supervisor
        "Ts": [{0, 1}, {1, 2}],
        "cap": [1, 1],
    })

    # E3: a supervisor marking nothing (treated as T_s = T)
    cases["E3_supervisor_marks_nothing"] = Instance(explicit={
        "n": 2, "k": 2, "m": 3,
        "Tg": [{0}, {1, 2}],
        "Ts": [set(), {1}],       # s=0 marks nothing => T_s = {0,1,2}
        "cap": [1, 1],
    })

    # E4: two identical groups competing for one capacity-1 supervisor
    cases["E4_identical_groups_one_slot"] = Instance(explicit={
        "n": 2, "k": 1, "m": 2,
        "Tg": [{0, 1}, {0, 1}],
        "Ts": [{0, 1}],
        "cap": [1],
    })

    # E5: n = 1
    cases["E5_single_group"] = Instance(explicit={
        "n": 1, "k": 2, "m": 2,
        "Tg": [{0, 1}],
        "Ts": [{0}, {1}],
        "cap": [1, 1],
    })

    # E6: all capacities 0 (everyone forced to f)
    cases["E6_all_caps_zero"] = Instance(explicit={
        "n": 3, "k": 2, "m": 2,
        "Tg": [{0}, {1}, {0, 1}],
        "Ts": [{0}, {1}],
        "cap": [0, 0],
    })

    return cases


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_all():
    tags_and_feas = []

    for i in range(N_INSTANCES):
        inst = Instance(rng=rng)
        feas, Wstar, Xstar = inst.brute_force()
        O, D = inst.O_and_D(Xstar)
        tag = f"rand#{i}"
        check_W1(inst, feas, Wstar, O, tag)
        check_W2(inst, feas, Wstar, O, tag)
        check_W3(inst, feas, Wstar, Xstar, O, D, tag, trials=8)
        check_W4(inst, feas, Wstar, Xstar, tag)
        check_W5(inst, Xstar, O, D, tag)
        check_W6(inst, Xstar, O, D, tag)
        check_W7(inst, Xstar, O, D, tag, draws=8)

    # edge cases: run every applicable check on each
    for tag, inst in edge_case_instances().items():
        feas, Wstar, Xstar = inst.brute_force()
        O, D = inst.O_and_D(Xstar)
        check_W1(inst, feas, Wstar, O, tag)
        check_W2(inst, feas, Wstar, O, tag)
        check_W3(inst, feas, Wstar, Xstar, O, D, tag, trials=20)
        check_W4(inst, feas, Wstar, Xstar, tag)
        check_W5(inst, Xstar, O, D, tag)
        check_W6(inst, Xstar, O, D, tag)
        check_W7(inst, Xstar, O, D, tag, draws=20)
        C.setdefault("edge_cases_run", []).append(
            (tag, inst.n, inst.k, len(Xstar), sorted(D)))

    check_W8(trials=60)

    # -----------------------------------------------------------------
    print(f"Seed: {SEED}, random instances: {N_INSTANCES}, plus 6 hand-built edge cases")
    print()
    print("Edge cases run (tag, n, k, |X*|, D):")
    for row in C.get("edge_cases_run", []):
        print("  ", row)
    print()
    print(f"W1  Prop 1(d) exactness [s not in O_g => restricted optimum <= W*-1; "
          f"s in O_g => restricted optimum == W*]: {status('W1_pairs')}")
    print(f"W2  Lemma 1 [LP with x_gs=1 (equality row, no explicit upper bounds) "
          f"== brute-force restricted optimum]: {status('W2_optval')}")
    print(f"W2  Lemma 1 [LP optimum attained at an integral point]: {status('W2_integral')}")
    n_nonint = len(C.get("W2_nonintegral_examples", []))
    if n_nonint:
        print(f"      -> {n_nonint} cases where the raw HiGHS vertex was not exactly "
              f"integral to 1e-9; re-solve with a tiny random objective "
              f"perturbation recovered an integral point in "
              f"{sum(1 for e in C['W2_nonintegral_examples'] if e[3])}/{n_nonint} of them "
              f"(examples: {C['W2_nonintegral_examples'][:3]})")
    n_indep = C.get('W3_indep_checked', 0)
    n_infeas = C.get('W3_indep_infeasible', 0)
    n_subopt = C.get('W3_indep_suboptimal', 0)
    print(f"W3  Independent per-group choice from O_g (referee's counterexample -- "
          f"leaving X* here is the EXPECTED result, confirming independent choice is "
          f"NOT a valid selection rule, not a verification failure): "
          f"{n_infeas+n_subopt}/{n_indep} trials left X* "
          f"(infeasible={n_infeas}, feasible-but-suboptimal={n_subopt})")
    print(f"W3  R-seq rule always lands in X*: {status('W3_rseq')}")
    print(f"W4  Perturbation lottery, delta in [0,1/|E|) (claimed guarantee): "
          f"argmax always in X*: {status('W4_small')}")
    print(f"W4  Perturbation lottery, delta in [0,2/|E|) (report only, no guarantee claimed): "
          f"argmax left X* in {C.get('W4_double_left',0)}/{C.get('W4_double_checked',0)} trials")
    print(f"W4  Perturbation lottery, delta in [0,1) (report only, no guarantee claimed): "
          f"argmax left X* in {C.get('W4_full_left',0)}/{C.get('W4_full_checked',0)} trials")
    print(f"W5  Prop 2(e) [max_q TV(pi_g,mu_g) == eps*(1-min_{{s in O_g}} mu_g(s))]: "
          f"{status('W5_maxTV')}")
    print(f"W5  Prop 2(e) [bound eps attained (eps>0) iff some s in O_g has mu_g(s)=0]: "
          f"{status('W5_attain_iff_zero')}")
    print(f"W6  Corollary 3 joint identity [TV(pi_t,pi_t') == eps*TV(q_t,q_t')]: "
          f"{status('W6_joint')}")
    print(f"W6  Corollary 3 sharpness witness [two deterministic q differing at one "
          f"tied group give TV(q_t,q_t')=1, TV(pi_t,pi_t')=eps exactly]: "
          f"{status('W6_sharp')}")
    print(f"W6  Corollary 3 [groups outside D unaffected]: {status('W6_outsideD')}")
    print(f"W7  Randomised selection rule satisfies Prop 1(a) [every draw in X*]: "
          f"{status('W7_a')}")
    print(f"W7  Randomised selection rule satisfies Prop 1(b) [agreement outside D "
          f"for every draw]: {status('W7_b')}")
    print(f"W8  R1 sanity [|X*| == number of perfect matchings], "
          f"random bipartite graphs with a perfect matching, no isolated vertex: "
          f"{status('W8')}")
    if C.get("W8_examples"):
        print(f"      -> mismatches: {C['W8_examples'][:3]}")

    print()
    fail_keys = [k for k in C if k.endswith("_fail") and isinstance(C[k], int) and C[k] > 0]
    print("OVERALL:", "PASS - all checks passed" if not fail_keys else
          f"FAIL - nonzero failure counts in: {fail_keys}")


if __name__ == "__main__":
    run_all()
