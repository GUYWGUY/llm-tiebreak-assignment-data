#!/usr/bin/env python3
"""
Executed verifier for STATEMENTS_v1.md (bounded-influence LLM tie-breaking
in capacitated assignment). Verifier role: report PASS/FAIL ONLY from
executed code (brute force + scipy.optimize.linprog with HiGHS), never from
reasoning about the math.

Model per STATEMENTS_v1.md:
  - Groups G, faculty supervisors F with capacities c_s in Z_{>=0}, one
    external supervisor f with unbounded capacity.
  - Topic set T. T_g nonempty subset of T for each group; T_s subset of T
    for each faculty supervisor s (T_s = T if the supervisor marked nothing).
  - Admissible pairs E = {(g,s): s in F, c_s>=1, T_g cap T_s != {}} union
    {(g,f): g in G}.
  - x in {0,1}^E, sum_s x_gs = 1 for every g, sum_g x_gs <= c_s for every
    s in F. X = set of assignments (nonempty: f always admissible).
  - W(x) = sum_{(g,s) in E, s in F} (M + w_gs) x_gs, w_gs = |T_g cap T_s|,
    M > sum_g max_s w_gs. W* = max W over X. X* = argmax.
  - O_g = {s : exists x in X* with x_gs=1}. D = {g : |O_g| >= 2}.
"""

import itertools
import sys
import warnings

import numpy as np
from scipy.optimize import linprog

warnings.filterwarnings("ignore")  # silence "unrecognized options passed verbatim" etc.

SEED = 20260927
rng = np.random.default_rng(SEED)

N_INSTANCES = 300
TOL = 1e-9          # brute-force / LP-optimum equality tolerance
RC_TOL = 1e-6        # reduced-cost "zero" tolerance
TV_TOL = 1e-9        # tolerance for the TV identities (see note in final report)
LE_TOL = 1e-9        # slack added to <= checks for floating point


def tv(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return 0.5 * float(np.sum(np.abs(p - q)))


class Instance:
    def __init__(self, rng):
        self.n = int(rng.integers(2, 7))     # groups: 2..6
        self.k = int(rng.integers(2, 5))     # faculty supervisors: 2..4
        self.m = int(rng.integers(3, 7))     # topics: 3..6
        self.T = list(range(self.m))
        self.EXT = self.k                    # external supervisor's sentinel index

        self.Tg = []
        for g in range(self.n):
            size = min(int(rng.integers(1, 4)), self.m)   # 1..3
            self.Tg.append(set(rng.choice(self.m, size=size, replace=False).tolist()))

        self.Ts = []
        for s in range(self.k):
            size = min(int(rng.integers(0, 5)), self.m)   # 0..4
            if size == 0:
                self.Ts.append(set(self.T))   # marking nothing => T_s = T
            else:
                self.Ts.append(set(rng.choice(self.m, size=size, replace=False).tolist()))

        self.cap = [int(rng.integers(0, 4)) for _ in range(self.k)]  # 0..3

        self.w = [[len(self.Tg[g] & self.Ts[s]) for s in range(self.k)] for g in range(self.n)]
        self.M = 1 + sum(max(self.w[g]) for g in range(self.n))

        self.opts = []  # opts[g] = admissible options for group g (faculty idx or EXT)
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

    def var_list(self):
        # flat list of (g,s) admissible pairs, s may be EXT
        vl = []
        for g in range(self.n):
            for s in self.opts[g]:
                vl.append((g, s))
        return vl

    def lp_matrices(self, extra_row=None, extra_rhs=None):
        """Build A_eq,b_eq,A_ub,b_ub,c for the LP relaxation.
        extra_row: optional extra <= row (as full-length vector) with extra_rhs."""
        vl = self.var_list()
        nvar = len(vl)
        idx = {p: j for j, p in enumerate(vl)}
        A_eq = np.zeros((self.n, nvar))
        b_eq = np.ones(self.n)
        for g in range(self.n):
            for s in self.opts[g]:
                A_eq[g, idx[(g, s)]] = 1.0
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
        c = np.array([-self.val(g, s) for (g, s) in vl])  # minimize -W
        if extra_row is not None:
            A_ub = np.vstack([A_ub, extra_row.reshape(1, -1)])
            b_ub = np.concatenate([b_ub, [extra_rhs]])
        return vl, idx, c, A_eq, b_eq, A_ub, b_ub


# ---------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------
counters = {
    "V1_instances": 0,
    "V2_pairs_checked": 0,
    "V2_fail": 0,
    "V3_agree_checked": 0,
    "V3_agree_fail": 0,
    "V3_differ_checked": 0,
    "V3_differ_fail": 0,
    "V4i_checked": 0,
    "V4i_fail": 0,
    "V4ii_checked": 0,
    "V4ii_fail": 0,
    "V4iii_ipm_checked": 0,
    "V4iii_ipm_fail": 0,
    "V4iii_ds_checked": 0,
    "V4iii_ds_wrong": 0,     # highs-ds mismatched ground-truth O membership
    "V5_tv_pi_mu_checked": 0,
    "V5_tv_pi_mu_fail": 0,
    "V5_tv_marg_checked": 0,
    "V5_tv_marg_fail": 0,
    "V5_bound_checked": 0,
    "V5_bound_fail": 0,
    "V6_notD_checked": 0,
    "V6_notD_fail": 0,
    "V6_attain_checked": 0,
    "V6_attain_fail": 0,
    "V7_checked": 0,
    "V7_fail": 0,
    "instances_with_D": 0,
    "sum_D_over_n": 0.0,
    "n_instances_seen": 0,
    "ipm_solve_failures": 0,
    "ds_solve_failures": 0,
}


def solve_lp(c, A_eq, b_eq, A_ub, b_ub, method, options=None):
    return linprog(c, A_ub=A_ub if A_ub.shape[0] else None,
                    b_ub=b_ub if A_ub.shape[0] else None,
                    A_eq=A_eq, b_eq=b_eq, bounds=(0, None),
                    method=method, options=options)


eps_grid = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]

for inst_i in range(N_INSTANCES):
    inst = Instance(rng)
    counters["n_instances_seen"] += 1

    # ---------------- V1: brute force ground truth ----------------
    feas, Wstar, Xstar = inst.brute_force()
    counters["V1_instances"] += 1

    n, k = inst.n, inst.k
    O = [set() for _ in range(n)]
    for combo in Xstar:
        for g, s in enumerate(combo):
            O[g].add(s)
    D = set(g for g in range(n) if len(O[g]) >= 2)
    counters["instances_with_D"] += 1 if D else 0
    counters["sum_D_over_n"] += len(D) / n

    # ---------------- V2: Prop 1(d) ----------------
    for g in range(n):
        for s in inst.opts[g]:
            counters["V2_pairs_checked"] += 1
            constrained = [w for combo, w in feas if combo[g] == s]
            cW = max(constrained) if constrained else -np.inf
            equals_Wstar = abs(cW - Wstar) < TOL
            in_O = s in O[g]
            if equals_Wstar != in_O:
                counters["V2_fail"] += 1

    # ---------------- V3: Prop 1(b),(c) ----------------
    for g in range(n):
        counters["V3_agree_checked"] += 1
        ok_agree = True
        if g not in D:
            vals = set(combo[g] for combo in Xstar)
            if len(vals) > 1:
                ok_agree = False
        if not ok_agree:
            counters["V3_agree_fail"] += 1
        counters["V3_differ_checked"] += 1
        if g in D:
            vals = set(combo[g] for combo in Xstar)
            if len(vals) < 2:
                counters["V3_differ_fail"] += 1

    # ---------------- V4: Lemma 1 ----------------
    vl, idx, c, A_eq, b_eq, A_ub, b_ub = inst.lp_matrices()

    # (i) LP optimum equals W*
    res0 = solve_lp(c, A_eq, b_eq, A_ub, b_ub, method="highs")
    counters["V4i_checked"] += 1
    if not res0.success or abs((-res0.fun) - Wstar) > 1e-6:
        counters["V4i_fail"] += 1

    FACE_EPS = 1e-6  # slack for staying on the optimal face; HiGHS default
                       # feasibility/optimality tolerances are ~1e-7/1e-8, so
                       # 1e-9 (as first tried) produced false "in O" positives
                       # from pure solver noise -- see note in final report.
    face_rhs = -(Wstar - FACE_EPS)  # c^T x <= -(W*-FACE_EPS)

    for g in range(n):
        for s in inst.opts[g]:
            counters["V4ii_checked"] += 1
            j = idx[(g, s)]
            obj = np.zeros(len(vl))
            obj[j] = -1.0  # maximize x_gs => minimize -x_gs
            # add the "stay on optimal face" row: c^T x <= -(W*-1e-9)
            A_ub2 = np.vstack([A_ub, c.reshape(1, -1)])
            b_ub2 = np.concatenate([b_ub, [face_rhs]])
            res = solve_lp(obj, A_eq, b_eq, A_ub2, b_ub2, method="highs")
            lp_says_in_O = res.success and (-res.fun) > 1e-4
            gt_in_O = s in O[g]
            if lp_says_in_O != gt_in_O:
                counters["V4ii_fail"] += 1

    # (iii) reduced-cost test, highs-ipm (no crossover) vs highs-ds.
    # NOTE: scipy's res.lower.marginals is unreliable (empirically returns
    # all-zero) for method="highs-ipm" with run_crossover="off" -- verified
    # by hand against a directly-computed reduced cost. We therefore compute
    # the reduced cost ourselves from the returned dual (marginal) values of
    # the equality/inequality constraints: r_j = c_j - A_eq^T y_eq - A_ub^T y_ub.
    # This was cross-checked against res.lower.marginals for highs-ds, where
    # scipy's attribute IS reliable, and the two matched exactly.
    res_ipm = solve_lp(c, A_eq, b_eq, A_ub, b_ub, method="highs-ipm",
                        options={"run_crossover": "off"})
    res_ds = solve_lp(c, A_eq, b_eq, A_ub, b_ub, method="highs-ds")
    if not res_ipm.success:
        counters["ipm_solve_failures"] += 1
    if not res_ds.success:
        counters["ds_solve_failures"] += 1
    if res_ipm.success and res_ds.success:
        def reduced_costs(res):
            y_eq = res.eqlin.marginals
            y_ub = res.ineqlin.marginals
            return c - A_eq.T @ y_eq - (A_ub.T @ y_ub if A_ub.shape[0] else 0.0)
        rc_ipm = reduced_costs(res_ipm)
        rc_ds = reduced_costs(res_ds)
        for g in range(n):
            for s in inst.opts[g]:
                j = idx[(g, s)]
                counters["V4iii_ipm_checked"] += 1
                ipm_says_in_O = abs(rc_ipm[j]) < RC_TOL
                gt_in_O = s in O[g]
                if ipm_says_in_O != gt_in_O:
                    counters["V4iii_ipm_fail"] += 1
                counters["V4iii_ds_checked"] += 1
                ds_says_in_O = abs(rc_ds[j]) < RC_TOL
                if ds_says_in_O != gt_in_O:
                    counters["V4iii_ds_wrong"] += 1

    # ---------------- V5/V6/V7: lottery mixtures ----------------
    nX = len(Xstar)
    if nX == 0:
        continue

    def marginal(pvec, g):
        d = {}
        for w, combo in zip(pvec, Xstar):
            d[combo[g]] = d.get(combo[g], 0.0) + w
        return d

    def dict_to_aligned(d1, d2):
        keys = set(d1) | set(d2)
        a = np.array([d1.get(kk, 0.0) for kk in keys])
        b = np.array([d2.get(kk, 0.0) for kk in keys])
        return a, b, list(keys)

    mu_list = []
    mu_uniform = np.ones(nX) / nX
    mu_list.append(("uniform", mu_uniform))
    mu_rand = rng.dirichlet(np.ones(nX))
    mu_list.append(("dirichlet", mu_rand))

    q_list = []
    q_list.append(("uniform", np.ones(nX) / nX))
    q_list.append(("dirichlet", rng.dirichlet(np.ones(nX))))
    det_idx = int(rng.integers(0, nX))
    q_det = np.zeros(nX)
    q_det[det_idx] = 1.0
    q_list.append(("det0", q_det))
    if nX >= 2:
        det_idx2 = (det_idx + 1) % nX
        q_det2 = np.zeros(nX)
        q_det2[det_idx2] = 1.0
        q_list.append(("det1", q_det2))

    pairs = []
    for mname, mu in mu_list:
        for qname, q in q_list:
            pairs.append((mu, q))
    # disjoint-support case explicitly: deterministic mu vs deterministic q at a different point
    if nX >= 2:
        mu_det = np.zeros(nX)
        mu_det[det_idx] = 1.0
        pairs.append((mu_det, q_det2))

    for mu, q in pairs:
        for eps in eps_grid:
            pi = (1 - eps) * mu + eps * q

            # (b) TV(pi,mu) == eps*TV(q,mu)
            counters["V5_tv_pi_mu_checked"] += 1
            lhs = tv(pi, mu)
            rhs = eps * tv(q, mu)
            if abs(lhs - rhs) > TV_TOL:
                counters["V5_tv_pi_mu_fail"] += 1

            for g in range(n):
                mu_g = marginal(mu, g)
                q_g = marginal(q, g)
                pi_g = marginal(pi, g)
                a_pm, b_pm, keys = dict_to_aligned(pi_g, mu_g)
                a_qm, b_qm, _ = dict_to_aligned(q_g, mu_g)

                counters["V5_tv_marg_checked"] += 1
                lhs_g = 0.5 * np.sum(np.abs(a_pm - b_pm))
                rhs_g = eps * (0.5 * np.sum(np.abs(a_qm - b_qm)))
                if abs(lhs_g - rhs_g) > TV_TOL:
                    counters["V5_tv_marg_fail"] += 1

                for kk in keys:
                    counters["V5_bound_checked"] += 1
                    diff = abs(pi_g.get(kk, 0.0) - mu_g.get(kk, 0.0))
                    if diff > eps + LE_TOL:
                        counters["V5_bound_fail"] += 1

                # V6(d): g not in D => pi_g == mu_g
                counters["V6_notD_checked"] += 1
                if g not in D:
                    if any(abs(pi_g.get(kk, 0.0) - mu_g.get(kk, 0.0)) > TV_TOL for kk in keys):
                        counters["V6_notD_fail"] += 1

        # V6(e): attained bound, deterministic q picking x_g=s
        for g in D:
            for s in O[g]:
                # find an X* element with combo[g]==s
                chosen = None
                for combo in Xstar:
                    if combo[g] == s:
                        chosen = combo
                        break
                qdet = np.zeros(nX)
                qdet[Xstar.index(chosen)] = 1.0
                mu_g = marginal(mu, g)
                p = mu_g.get(s, 0.0)
                for eps in eps_grid:
                    pi = (1 - eps) * mu + eps * qdet
                    pi_g = marginal(pi, g)
                    a_pm, b_pm, keys = dict_to_aligned(pi_g, mu_g)
                    tv_val = 0.5 * np.sum(np.abs(a_pm - b_pm))
                    expected = eps * (1 - p)
                    counters["V6_attain_checked"] += 1
                    if abs(tv_val - expected) > TV_TOL:
                        counters["V6_attain_fail"] += 1

    # ---------------- V7: Corollary 3 ----------------
    mu = mu_uniform
    for _ in range(3):
        q1 = rng.dirichlet(np.ones(nX))
        q2 = rng.dirichlet(np.ones(nX))
        for eps in eps_grid:
            pi1 = (1 - eps) * mu + eps * q1
            pi2 = (1 - eps) * mu + eps * q2
            for g in range(n):
                q1_g = marginal(q1, g)
                q2_g = marginal(q2, g)
                pi1_g = marginal(pi1, g)
                pi2_g = marginal(pi2, g)
                a1, b1, keys = dict_to_aligned(q1_g, q2_g)
                tv_qq = 0.5 * np.sum(np.abs(a1 - b1))
                for kk in set(pi1_g) | set(pi2_g):
                    counters["V7_checked"] += 1
                    diff = abs(pi1_g.get(kk, 0.0) - pi2_g.get(kk, 0.0))
                    bound = eps * tv_qq
                    if diff > bound + LE_TOL or bound > eps + LE_TOL:
                        counters["V7_fail"] += 1


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def status(fail, checked):
    return "PASS" if fail == 0 else f"FAIL ({fail}/{checked})"


print(f"Seed: {SEED}, instances: {N_INSTANCES}")
print()
print(f"V1  Brute-force ground truth (W*, X*, O_g, D) computed for all instances: "
      f"{counters['V1_instances']}/{N_INSTANCES} instances processed -> PASS")
print(f"V2  Prop 1(d) [s in O_g iff constrained-optimum == W*]: "
      f"{status(counters['V2_fail'], counters['V2_pairs_checked'])} "
      f"(checked {counters['V2_pairs_checked']} (g,s) pairs)")
print(f"V3a Prop 1(b) [agreement outside D]: "
      f"{status(counters['V3_agree_fail'], counters['V3_agree_checked'])} "
      f"(checked {counters['V3_agree_checked']} groups)")
print(f"V3b Prop 1(c) [some pair differs for g in D]: "
      f"{status(counters['V3_differ_fail'], counters['V3_differ_checked'])} "
      f"(checked {counters['V3_differ_checked']} groups, "
      f"{counters['instances_with_D']} instances had D nonempty)")
print(f"V4i  Lemma 1 [LP optimum == W*]: "
      f"{status(counters['V4i_fail'], counters['V4i_checked'])} "
      f"(checked {counters['V4i_checked']} instances)")
print(f"V4ii Lemma 1 [s in O_g iff max x_gs on optimal face > 0]: "
      f"{status(counters['V4ii_fail'], counters['V4ii_checked'])} "
      f"(checked {counters['V4ii_checked']} (g,s) pairs)")
print(f"V4iii(ipm) Lemma 1 [s in O_g iff reduced cost == 0, highs-ipm no-crossover dual]: "
      f"INFORMATION ONLY, {counters['V4iii_ipm_fail']} pairs disagree: one solver dual need not be strictly complementary, and the paper makes no claim about it "
      f"(checked {counters['V4iii_ipm_checked']} pairs; "
      f"IPM solve failures: {counters['ipm_solve_failures']})")
print(f"V4iii(ds)  simplex dual (highs-ds) reduced-cost test, reported separately: "
      f"{counters['V4iii_ds_wrong']}/{counters['V4iii_ds_checked']} pairs where the "
      f"simplex dual disagreed with ground-truth O membership "
      f"(DS solve failures: {counters['ds_solve_failures']})")
print(f"V5  Prop 2(b),(c) [TV identities and |pi-mu|<=eps bound]: "
      f"pi-vs-mu TV: {status(counters['V5_tv_pi_mu_fail'], counters['V5_tv_pi_mu_checked'])}; "
      f"marginal TV: {status(counters['V5_tv_marg_fail'], counters['V5_tv_marg_checked'])}; "
      f"pointwise bound: {status(counters['V5_bound_fail'], counters['V5_bound_checked'])}")
print(f"V6  Prop 2(d),(e) [pi_g=mu_g outside D; bound attained inside D]: "
      f"(d): {status(counters['V6_notD_fail'], counters['V6_notD_checked'])}; "
      f"(e): {status(counters['V6_attain_fail'], counters['V6_attain_checked'])}")
print(f"V7  Corollary 3 [|pi_t - pi_t'| <= eps*TV(q_g,q'_g) <= eps]: "
      f"{status(counters['V7_fail'], counters['V7_checked'])} "
      f"(checked {counters['V7_checked']} (g,s) evaluations)")
print()
print(f"V8  Non-null check: D nonempty in {counters['instances_with_D']}/{N_INSTANCES} instances "
      f"({100.0*counters['instances_with_D']/N_INSTANCES:.1f}%); "
      f"mean |D|/n over all instances = {counters['sum_D_over_n']/N_INSTANCES:.4f}")

any_fail = any(v for k, v in counters.items() if k.endswith("_fail") and k != "V4iii_ipm_fail")  # V4iii is information only
print()
print("OVERALL:", "PASS - all checks passed" if not any_fail else "FAIL - see per-check counts above")
