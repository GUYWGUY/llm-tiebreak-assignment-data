"""
Second-domain illustration (paper 07): reviewer-paper assignment on PrefLib dataset 00037
(AAMAS bidding data), file 00037-00000003 (AAMAS 2021). The raw files are NOT in the
repository; run code/fetch_preflib_00037.py first (licence reasoning: data_public/README.md).

Model (maps to proofs/STATEMENTS_v4.md with papers = groups, reviewers = supervisors):
  scores   yes = 3, maybe = 2, no bid = 1, conflict = inadmissible (variant A, primary);
           variant B (sensitivity): no bid = "no" = inadmissible, so only yes / maybe pairs.
  sum_r x_pr = k for every kept paper (k = 1 or 3), sum_p x_pr <= c_r, x in {0,1}.
  No external fallback; papers with fewer than k admissible reviewers are dropped.
  Objective: maximise W(x) = sum w_pr x_pr (integer valued).
  Capacities: (ratio) total C = round(rho * k * n), c_r in {floor(C/m), ceil(C/m)}, the
  reviewers receiving the extra unit drawn uniformly at random (seeded; 5 draws);
  (uniform) c_r = c for all r. Reviewers with c_r = 0 have no admissible pair (E needs c_s >= 1).

Computation, per instance:
  1. LP (HiGHS via highspy) with column bounds [0,1]. The constraint matrix is the incidence
     matrix of a bipartite graph plus bounds, hence the vertex returned by simplex is integral;
     integrality and optimality are CERTIFIED in integer arithmetic below (rounded duals,
     exact dual feasibility and complementary slackness), not assumed.
  2. CBC (PuLP) MIP solve of the same instance, time limit, for W* and solve time.
  3. Exact tie structure for ALL admissible pairs via the min-cost-flow residual graph of the
     certified optimum x*: with integer node potentials, every residual arc has reduced cost
     >= 0; for a pair (p,r) with x*_pr = 0, W* - W*(x_pr = 1) = rc(p->r) + dist(r -> p) in
     reduced costs (inf = the restricted problem is infeasible). A pair is in some optimum iff
     that gap is 0. (Standard min-cost-flow optimality argument; cross-checked in step 4.)
  4. The fix-and-resolve test of Prop. 1(d) (tolerance 1/2) on a random sample of admissible
     pairs, with warm-started HiGHS LP re-solves (and CBC on a small sub-sample), compared
     pair by pair with the gaps from step 3.
Seed 20260928 throughout.
"""
import csv, hashlib, json, math, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
import highspy
import pulp

SEED = 20260928
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_public" / "preflib_00037_cache"
OUT = ROOT / "results"
SCORE_A = {"yes": 3, "maybe": 2, None: 1}  # conflict inadmissible
SCORE_B = {"yes": 3, "maybe": 2}           # no bid and conflict inadmissible
BIG = 1 << 13                               # > number of nodes; path weight = BIG*cost + hops
CBC_TIME_LIMIT = 900
N_CAP_DRAWS = 5
SAMPLE_PAIRS = 300          # random admissible pairs per tested configuration
SAMPLE_PAPERS_PRIMARY = 100 # papers whose every pair is tested: primary configurations
SAMPLE_PAPERS_OTHER = 10    # papers whose every pair is tested: all other tested configurations
CBC_FIX_SUB = 4             # CBC fix-and-resolve pairs (gap 0, 1, 2, >=3), primary configurations only


# ---------------------------------------------------------------- data
def load():
    csvp, catp = CACHE / "00037-00000003.csv", CACHE / "00037-00000003.cat"
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (csvp, catp)}
    rows = list(csv.DictReader(open(csvp, encoding="utf-8")))
    bidders = sorted({r["Bidder"] for r in rows}, key=lambda b: (b.split("-")[0], int(b.split("-")[1])))
    bidx = {b: i for i, b in enumerate(bidders)}
    papers = sorted({int(r["Submission"]) for r in rows})
    # header of the .cat file
    head = [l for l in open(catp, encoding="utf-8") if l.startswith("#")]
    meta = {}
    for l in head:
        k, _, v = l[2:].partition(":")
        meta[k.strip()] = v.strip()
    n_alt, n_vot = int(meta["NUMBER ALTERNATIVES"]), int(meta["NUMBER VOTERS"])
    cats = [meta[f"CATEGORY NAME {i}"] for i in range(1, int(meta["NUMBER CATEGORIES"]) + 1)]
    assert papers == list(range(1, n_alt + 1)), "submission ids are not 1..n"
    m, n = len(bidders), n_alt
    assert m == n_vot
    bid = np.full((m, n), "", dtype=object)
    seen = set()
    for r in rows:
        key = (r["Bidder"], r["Submission"])
        assert key not in seen, "duplicate bid"
        seen.add(key)
        bid[bidx[r["Bidder"]], int(r["Submission"]) - 1] = r["Bid"]
    # cross-check with the .cat file: multiset of per-voter category partitions
    cat_profiles = Counter()
    for l in open(catp, encoding="utf-8"):
        if l.startswith("#") or not l.strip():
            continue
        mult, rest = l.split(":", 1)
        parts = []
        for g in re.finditer(r"\{([^}]*)\}|(\d+)", rest):
            parts.append(frozenset(int(x) for x in g.group(1).split(",") if x.strip()) if g.group(1) is not None
                         else frozenset([int(g.group(2))]))
        assert len(parts) == len(cats)
        assert set().union(*parts) == set(range(1, n + 1)) and sum(map(len, parts)) == n
        cat_profiles[tuple(parts)] += int(mult)
    csv_profiles = Counter()
    for i in range(m):
        yes = frozenset(j + 1 for j in range(n) if bid[i, j] == "yes")
        may = frozenset(j + 1 for j in range(n) if bid[i, j] == "maybe")
        con = frozenset(j + 1 for j in range(n) if bid[i, j] == "conflict")
        rest = frozenset(range(1, n + 1)) - yes - may - con
        csv_profiles[(yes, may, rest, con)] += 1
    cat_csv_match = cat_profiles == csv_profiles
    roles = Counter(b.split("-")[0] for b in bidders)
    bid_counts = Counter(bid.ravel().tolist())
    desc = {
        "file_sha256": sha, "cat_header": {k: meta[k] for k in meta if not k.startswith("ALTERNATIVE NAME")},
        "cat_category_names": cats, "n_voters_reviewers": m, "n_alternatives_papers": n,
        "reviewer_roles_from_csv_prefix": dict(roles),
        "csv_rows": len(rows), "csv_bid_values": dict(Counter(r["Bid"] for r in rows)),
        "matrix_counts": {("no bid" if k == "" else k): v for k, v in bid_counts.items()},
        "cat_matches_csv_as_multiset_of_voter_partitions": bool(cat_csv_match),
        "alternative_names_example": meta.get("ALTERNATIVE NAME 1"),
    }
    yes_ = (bid == "yes").sum(0); may_ = (bid == "maybe").sum(0)
    desc["per_paper_yes_plus_maybe"] = {"min": int((yes_ + may_).min()), "median": float(np.median(yes_ + may_)),
                                         "max": int((yes_ + may_).max()),
                                         "papers_with_0": int(((yes_ + may_) == 0).sum()),
                                         "papers_with_lt3": int(((yes_ + may_) < 3).sum())}
    ypr = ((bid == "yes") | (bid == "maybe")).sum(1)
    desc["per_reviewer_yes_plus_maybe"] = {"min": int(ypr.min()), "median": float(np.median(ypr)), "max": int(ypr.max()),
                                            "reviewers_with_0": int((ypr == 0).sum())}
    return bid, bidders, desc


def score_matrix(bid, variant):
    m, n = bid.shape
    S = np.full((m, n), -1, dtype=np.int64)  # -1 = inadmissible
    table = SCORE_A if variant == "A" else SCORE_B
    for lab, sc in table.items():
        S[bid == ("" if lab is None else lab)] = sc
    return S


# ---------------------------------------------------------------- instance
def build(S, k, caps):
    m, n = S.shape
    adm = (S >= 1) & (caps[:, None] >= 1)
    deg = adm.sum(0)
    kept = np.where(deg >= k)[0]
    dropped = n - len(kept)
    revs = np.where(caps >= 1)[0]
    pmap = {p: i for i, p in enumerate(kept)}
    rmap = {r: i for i, r in enumerate(revs)}
    rr, pp = np.nonzero(adm[:, kept])
    P = pp.astype(np.int64)                     # kept-paper index
    R = np.array([rmap[r] for r in rr], dtype=np.int64)
    W = S[rr, kept[pp]].astype(np.int64)
    return dict(k=k, n=len(kept), m=len(revs), P=P, R=R, W=W, cap=caps[revs].astype(np.int64),
                dropped=int(dropped), kept=kept, revs=revs)


def lp_model(inst):
    n, m, P, R, W = inst["n"], inst["m"], inst["P"], inst["R"], inst["W"]
    E = len(P)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("random_seed", SEED % 2147483647)
    h.setOptionValue("threads", 1)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = E, n + m
    lp.col_cost_ = (-W).astype(float)
    lp.col_lower_ = np.zeros(E); lp.col_upper_ = np.ones(E)
    lp.row_lower_ = np.concatenate([np.full(n, inst["k"], float), np.full(m, -highspy.kHighsInf)])
    lp.row_upper_ = np.concatenate([np.full(n, inst["k"], float), inst["cap"].astype(float)])
    A = sp.csc_matrix((np.ones(2 * E), (np.concatenate([P, n + R]), np.concatenate([np.arange(E)] * 2))),
                      shape=(n + m, E))
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    h.passModel(lp)
    return h


def lp_solve(h):
    t = time.perf_counter(); h.run(); dt = time.perf_counter() - t
    st = h.modelStatusToString(h.getModelStatus())
    return st, dt


def certify(inst, x, y):
    """Integer certificate. x: 0/1 primal (rounded), y: rounded row duals of the min problem.
    Returns (ok, rc) where rc = reduced cost of arc p->r in the flow network."""
    n, m, P, R, W, k, cap = inst["n"], inst["m"], inst["P"], inst["R"], inst["W"], inst["k"], inst["cap"]
    yp, yr = y[:n], y[n:]
    pi_p, pi_r = yp, -yr                      # potentials; pi_T = 0
    rc = -W - pi_p[P] + pi_r[R]               # reduced cost of p->r (cost -w)
    load = np.bincount(R, weights=x, minlength=m).astype(np.int64)
    feas = (np.bincount(P, weights=x, minlength=n) == k).all() and (load <= cap).all()
    ok = bool(feas) and (pi_r >= 0).all()
    ok &= bool((rc[x == 0] >= 0).all() and (rc[x == 1] <= 0).all())
    ok &= bool((pi_r[load < cap] == 0).all())   # r->T residual arc: reduced cost -pi_r >= 0
    return ok, rc, load


def residual(inst, x, rc, load, zero_only):
    n, m, P, R, cap = inst["n"], inst["m"], inst["P"], inst["R"], inst["cap"]
    T = n + m
    src, dst, cost = [], [], []
    f0, f1 = x == 0, x == 1
    src.append(P[f0]); dst.append(n + R[f0]); cost.append(rc[f0])       # add pair
    src.append(n + R[f1]); dst.append(P[f1]); cost.append(-rc[f1])      # remove pair
    pi_r = -(inst["_yr"])
    # r->T (spare capacity): reduced cost 0 - pi_r + pi_T = -pi_r (certify() ensured pi_r = 0 there)
    a = np.where(load < cap)[0]; src.append(n + a); dst.append(np.full(len(a), T)); cost.append(-pi_r[a])
    # T->r (backward, load > 0): reduced cost +pi_r
    b = np.where(load > 0)[0]; src.append(np.full(len(b), T)); dst.append(n + b); cost.append(pi_r[b])
    s, d, c = np.concatenate(src), np.concatenate(dst), np.concatenate(cost)
    assert (c >= 0).all()
    if zero_only:
        z = c == 0
        s, d, c = s[z], d[z], c[z]
    return s, d, c, T + 1


def tie_structure(inst, x, rc, load):
    n, m, P, R = inst["n"], inst["m"], inst["P"], inst["R"]
    s, d, c, N = residual(inst, x, rc, load, zero_only=False)
    G = sp.csr_matrix((c.astype(float) * BIG + 1.0, (s, d)), shape=(N, N))
    t = time.perf_counter()
    rev_nodes = n + np.arange(m)
    dist = dijkstra(G, directed=True, indices=rev_nodes)       # m x N
    t_dij = time.perf_counter() - t
    gap = np.full(len(P), -1, dtype=np.int64)                  # -1 = pair in x*
    f0 = np.where(x == 0)[0]
    dd = dist[R[f0], P[f0]]
    inf = ~np.isfinite(dd)
    g = rc[f0] + np.floor(np.where(inf, 0, dd) / BIG).astype(np.int64)
    g[inf] = 10 ** 9                                           # restricted problem infeasible
    gap[f0] = g
    # SCC of the zero-reduced-cost residual graph (cross-check and removable reference pairs)
    zs, zd, _, _ = residual(inst, x, rc, load, zero_only=True)
    Z = sp.csr_matrix((np.ones(len(zs)), (zs, zd)), shape=(N, N))
    _, lab = connected_components(Z, directed=True, connection="strong")
    in_zero_cycle_add = (x == 0) & (rc == 0) & (lab[P] == lab[n + R])
    in_zero_cycle_rem = (x == 1) & (rc == 0) & (lab[P] == lab[n + R])
    assert np.array_equal(in_zero_cycle_add, gap == 0), "SCC and distance criteria disagree"
    some = (x == 1) | (gap == 0)                 # pair used in some optimum
    allo = (x == 1) & ~in_zero_cycle_rem         # pair used in every optimum
    U = np.bincount(P, weights=some, minlength=n).astype(int)
    F = np.bincount(P, weights=allo, minlength=n).astype(int)
    optional = U - F                              # reviewers in some but not all optimal sets of p
    tied = optional > 0
    return gap, tied, U, F, optional, t_dij


def cbc_solve(inst, fix=None):
    n, m, P, R, W = inst["n"], inst["m"], inst["P"], inst["R"], inst["W"]
    prob = pulp.LpProblem("aamas", pulp.LpMaximize)
    xs = [pulp.LpVariable(f"x{e}", cat="Binary") for e in range(len(P))]
    prob += pulp.lpDot(W.tolist(), xs)
    byp, byr = defaultdict(list), defaultdict(list)
    for e in range(len(P)):
        byp[P[e]].append(xs[e]); byr[R[e]].append(xs[e])
    for p in range(n):
        prob += pulp.lpSum(byp[p]) == inst["k"]
    for r in range(m):
        prob += pulp.lpSum(byr[r]) <= int(inst["cap"][r])
    if fix is not None:
        prob += xs[fix] == 1
    t = time.perf_counter()
    prob.solve(pulp.PULP_CBC_CMD(msg=0, threads=1, timeLimit=CBC_TIME_LIMIT,
                                 options=[f"randomSeed {SEED}", f"randomCbcSeed {SEED}"]))
    dt = time.perf_counter() - t
    st = pulp.LpStatus[prob.status]
    val = pulp.value(prob.objective) if st == "Optimal" else None
    return st, (None if val is None else int(round(val))), dt


# ---------------------------------------------------------------- one configuration
def run_config(S, variant, k, cap_mode, par, draw, do_sample, do_cbc, primary=False):
    m_all, n_all = S.shape
    if cap_mode == "ratio":
        adm_deg = (S >= 1).sum(0)
        n_keep = int((adm_deg >= k).sum())
        C = int(round(par * k * n_keep))
        base, extra = divmod(C, m_all)
        rng = np.random.default_rng([SEED, ord(variant), k, int(round(par * 100)), draw])
        caps = np.full(m_all, base, dtype=np.int64)
        caps[rng.permutation(m_all)[:extra]] += 1
    else:
        caps = np.full(m_all, int(par), dtype=np.int64)
    inst = build(S, k, caps)
    n, m, E = inst["n"], inst["m"], len(inst["P"])
    res = dict(variant=variant, k=k, cap_mode=cap_mode, param=par, cap_draw=draw,
               papers_total=n_all, papers_kept=n, papers_dropped=inst["dropped"],
               reviewers_total=m_all, reviewers_with_capacity=m, admissible_pairs_E=E,
               total_capacity=int(inst["cap"].sum()), demand=k * n,
               capacity_over_demand=round(int(inst["cap"].sum()) / (k * n), 4) if n else None,
               capacity_values=dict(Counter(int(c) for c in caps)))
    h = lp_model(inst)
    st, dt = lp_solve(h)
    res["lp_status"], res["lp_time_s"] = st, round(dt, 2)
    if st != "Optimal":
        res["feasible"] = False
        if do_cbc:
            cst, cval, cdt = cbc_solve(inst)
            res.update(cbc_status=cst, cbc_W=cval, cbc_time_s=round(cdt, 2))
        return res
    res["feasible"] = True
    sol = h.getSolution()
    xv = np.array(sol.col_value); y = np.array(sol.row_dual)
    x = np.rint(xv).astype(np.int64); yi = np.rint(y).astype(np.int64)
    res["lp_primal_max_rounding"] = float(np.abs(xv - x).max())
    res["lp_dual_max_rounding"] = float(np.abs(y - yi).max())
    inst["_yr"] = yi[n:]
    ok, rc, load = certify(inst, x, yi)
    res["certified_optimal_integer"] = ok
    assert ok, "integer optimality certificate failed"
    Wstar = int((inst["W"] * x).sum())
    res["W_star"] = Wstar
    res["lp_objective"] = -h.getInfo().objective_function_value
    gap, tied, U, F, optional, t_dij = tie_structure(inst, x, rc, load)
    res["tie_structure_time_s"] = round(t_dij, 2)
    res["tied_papers_D"] = int(tied.sum())
    res["share_tied"] = round(float(tied.mean()), 4)
    if k == 1:
        res["mean_alternatives_per_tied_paper"] = round(float((U[tied] - 1).mean()), 3) if tied.any() else None
        res["alternatives_per_tied_paper_hist"] = dict(sorted(Counter((U[tied] - 1).tolist()).items()))
    else:
        res["mean_optional_reviewers_per_tied_paper"] = round(float(optional[tied].mean()), 3) if tied.any() else None
        res["mean_reviewers_in_some_optimum_per_tied_paper"] = round(float(U[tied].mean()), 3) if tied.any() else None
        res["mean_reviewers_in_every_optimum_per_tied_paper"] = round(float(F[tied].mean()), 3) if tied.any() else None
        res["optional_reviewers_per_tied_paper_hist"] = dict(sorted(Counter(optional[tied].tolist()).items()))
    res["pairs_in_some_optimum"] = int(((x == 1) | (gap == 0)).sum())
    g0 = gap[x == 0]
    res["gap_hist_pairs_not_in_reference"] = {
        "0": int((g0 == 0).sum()), "1": int((g0 == 1).sum()), "2": int((g0 == 2).sum()),
        "3..9": int(((g0 >= 3) & (g0 <= 9)).sum()), ">=10 (feasible)": int(((g0 >= 10) & (g0 < 10 ** 9)).sum()),
        "fix infeasible": int((g0 == 10 ** 9).sum())}
    res["near_tie_pairs_gap_1"] = int((g0 == 1).sum())
    res["papers_with_near_tie_but_not_tied"] = int(len(set(inst["P"][(gap == 1)].tolist()) - set(np.where(tied)[0].tolist())))
    # ---------------- fix-and-resolve sample (Prop. 1(d), tolerance 1/2)
    if do_sample:
        rng = np.random.default_rng([SEED, 99, ord(variant), k, int(round(par * 100))])
        Eidx = np.arange(len(gap))
        s1 = rng.choice(Eidx, size=min(SAMPLE_PAIRS, len(Eidx)), replace=False)
        papers = rng.choice(np.arange(n), size=min(SAMPLE_PAPERS_PRIMARY if primary else SAMPLE_PAPERS_OTHER, n), replace=False)
        s2 = Eidx[np.isin(inst["P"], papers)]
        sample = np.unique(np.concatenate([s1, s2]))
        mism, nsolved, vals_minus1, nonint, t0 = 0, 0, 0, 0, time.perf_counter()
        in_opt_test = 0
        for e in sample:
            if x[e] == 1:
                val = Wstar                         # x* itself satisfies the fixing
            else:
                h.changeColBounds(int(e), 1.0, 1.0)
                h.run()
                stt = h.modelStatusToString(h.getModelStatus())
                if stt == "Optimal":
                    val = -h.getInfo().objective_function_value
                    if abs(val - round(val)) > 1e-6:
                        nonint += 1
                else:
                    val = None
                h.changeColBounds(int(e), 0.0, 1.0)
                nsolved += 1
            test_in = val is not None and val >= Wstar - 0.5
            in_opt_test += test_in
            expect_in = (x[e] == 1) or gap[e] == 0
            if val is not None and not (x[e] == 1):
                if int(round(Wstar - val)) != gap[e]:
                    mism += 1
                vals_minus1 += int(round(val)) == Wstar - 1
            elif val is None and gap[e] != 10 ** 9:
                mism += 1
            if test_in != expect_in:
                mism += 1
        res["fix_resolve_sample"] = dict(
            pairs_tested=int(len(sample)), random_pairs=int(len(s1)), papers_fully_tested=int(len(papers)),
            lp_resolves=nsolved, time_s=round(time.perf_counter() - t0, 1),
            pairs_in_some_optimum_by_test=int(in_opt_test),
            restricted_values_equal_Wstar_minus_1=int(vals_minus1),
            nonintegral_restricted_lp_values=int(nonint),
            mismatches_with_flow_gaps=int(mism))
        # CBC fix-and-resolve on a small sub-sample: pairs with gap 0, 1 and larger, if present
        if do_cbc and primary and CBC_FIX_SUB > 0:
            sub = []
            for target in (0, 1, 2):
                c = [e for e in sample if x[e] == 0 and gap[e] == target]
                sub += c[:1]
            c = [e for e in sample if x[e] == 0 and 3 <= gap[e] < 10 ** 9]
            sub += c[:1]
            cm, ctimes = 0, []
            for e in sub:
                cst, cval, cdt = cbc_solve(inst, fix=int(e))
                ctimes.append(cdt)
                if cst != "Optimal" or Wstar - cval != gap[e]:
                    cm += 1
            res["cbc_fix_resolve_subsample"] = dict(pairs=len(sub), gaps=[int(gap[e]) for e in sub],
                                                    mismatches=cm, mean_time_s=round(float(np.mean(ctimes)), 1) if ctimes else None)
    if do_cbc:
        cst, cval, cdt = cbc_solve(inst)
        res.update(cbc_status=cst, cbc_W=cval, cbc_time_s=round(cdt, 2), cbc_matches_lp=(cval == Wstar))
    return res


def selftest(trials=300):
    """Brute force on small random instances: the flow gaps must equal W* - W*(x_pr = 1) for
    every admissible pair (infeasible restricted problem = 10**9), and D must match."""
    import itertools
    rng = np.random.default_rng([SEED, 1])
    checked = 0
    for t in range(trials):
        n, m, k = int(rng.integers(2, 6)), int(rng.integers(2, 5)), int(rng.integers(1, 3))
        S = rng.integers(-1, 4, size=(m, n)); S[S == 0] = 1
        caps = rng.integers(0, 4, size=m)
        inst = build(S, k, caps)
        if inst["n"] == 0:
            continue
        P, R, W = inst["P"], inst["R"], inst["W"]
        E = len(P)
        choices = [[c for c in itertools.combinations(np.where(P == p)[0], k)] for p in range(inst["n"])]
        best, bestfix = None, np.full(E, -10 ** 9)
        optsets = defaultdict(set)
        sols = []
        for combo in itertools.product(*choices):
            x = np.zeros(E, dtype=np.int64); x[list(itertools.chain(*combo))] = 1
            if (np.bincount(R, weights=x, minlength=inst["m"]) > inst["cap"]).any():
                continue
            val = int((W * x).sum()); sols.append((val, combo))
            best = val if best is None else max(best, val)
            bestfix = np.where(x == 1, np.maximum(bestfix, val), bestfix)
        h = lp_model(inst); st, _ = lp_solve(h)
        assert (best is None) == (st != "Optimal"), (t, st, best)
        if best is None:
            continue
        sol = h.getSolution()
        x = np.rint(np.array(sol.col_value)).astype(np.int64); yi = np.rint(np.array(sol.row_dual)).astype(np.int64)
        inst["_yr"] = yi[inst["n"]:]
        ok, rc, load = certify(inst, x, yi); assert ok, t
        assert int((W * x).sum()) == best
        gap, tied, U, F, optional, _ = tie_structure(inst, x, rc, load)
        for e in range(E):
            if x[e] == 1:
                continue
            exp = 10 ** 9 if bestfix[e] == -10 ** 9 else best - bestfix[e]
            assert gap[e] == exp, (t, e, gap[e], exp)
        for p in range(inst["n"]):
            sets = {c[p] for v, c in sols if v == best}
            assert (len(sets) >= 2) == bool(tied[p]), (t, p)
        checked += 1
    return checked


def main():
    n_self = selftest()
    print("selftest instances checked:", n_self, flush=True)
    variants = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A", "B"]
    ks = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 3]
    bid, bidders, desc = load()
    out = {"seed": SEED, "selftest_bruteforce_instances_passed": n_self, "source": "PrefLib 00037, file 00037-00000003 (AAMAS 2021)", "data": desc,
           "settings": dict(sample_pairs=SAMPLE_PAIRS, sample_papers_primary=SAMPLE_PAPERS_PRIMARY,
                            sample_papers_other=SAMPLE_PAPERS_OTHER, cbc_time_limit_s=CBC_TIME_LIMIT,
                            cap_draws=N_CAP_DRAWS, cbc_fix_subsample=CBC_FIX_SUB,
                            scores_A="yes=3, maybe=2, no bid=1, conflict inadmissible",
                            scores_B="yes=3, maybe=2, no bid and conflict inadmissible"),
           "configs": []}
    t_all = time.perf_counter()
    tag = "_".join(variants) + "_k" + "".join(map(str, ks))
    for variant in variants:
        S = score_matrix(bid, variant)
        m, n = S.shape
        for k in ks:
            for rho in (1.0, 1.2, 1.5):
                for draw in range(N_CAP_DRAWS):
                    r = run_config(S, variant, k, "ratio", rho, draw, do_sample=(draw == 0), do_cbc=(draw == 0),
                                   primary=(variant == "A" and rho == 1.0 and draw == 0))
                    out["configs"].append(r); print(json.dumps({kk: r.get(kk) for kk in ("variant", "k", "cap_mode", "param", "cap_draw", "papers_kept", "W_star", "tied_papers_D", "share_tied", "cbc_time_s", "lp_status")}), flush=True)
            deg = (S >= 1).sum(0); n_keep = int((deg >= k).sum())
            for c in sorted({math.ceil(k * n_keep / m), math.ceil(1.5 * k * n_keep / m)}):
                r = run_config(S, variant, k, "uniform", c, 0, do_sample=True, do_cbc=True)
                out["configs"].append(r); print(json.dumps({kk: r.get(kk) for kk in ("variant", "k", "cap_mode", "param", "papers_kept", "W_star", "tied_papers_D", "share_tied", "cbc_time_s", "lp_status")}), flush=True)
            json.dump(out, open(OUT / f"second_domain_aamas_{tag}.json", "w"), indent=1, default=int)
    out["total_runtime_s"] = round(time.perf_counter() - t_all, 1)
    json.dump(out, open(OUT / f"second_domain_aamas_{tag}.json", "w"), indent=1, default=int)


def merge_and_tables():
    """Merge the per-run JSON files into results/second_domain_aamas.json and print the
    Markdown tables used in results/SECOND_DOMAIN_AAMAS_2026-09-28.md."""
    parts = sorted(OUT.glob("second_domain_aamas_*_k*.json"))
    runs = [json.load(open(p)) for p in parts]
    merged = {k: v for k, v in runs[0].items() if k not in ("configs", "total_runtime_s")}
    merged["runs"] = {p.name: r.get("total_runtime_s") for p, r in zip(parts, runs)}
    order = {"A": 0, "B": 1}
    merged["configs"] = sorted([c for r in runs for c in r["configs"]],
                               key=lambda c: (order[c["variant"]], c["k"], c["cap_mode"] != "ratio", c["param"], c["cap_draw"]))
    json.dump(merged, open(OUT / "second_domain_aamas.json", "w"), indent=1, default=int)
    C = merged["configs"]

    def fmt(v, pct=False):
        return "n/a" if v is None else (f"{v:.1%}" if pct else str(v))

    for variant in ("A", "B"):
        for k in (1, 3):
            print(f"\n#### Variant {variant}, k = {k}\n")
            alt = "mean alternatives per tied paper" if k == 1 else "mean optional reviewers per tied paper"
            print(f"| capacity | papers kept / dropped | reviewers with c >= 1 | abs(E) | cap / demand | W* | abs(D) | abs(D)/n | {alt} | pairs in some optimum | pairs with gap 1 (W* - 1) | LP s | CBC s (status) |")
            print("|" + "---|" * 13)
            for c in C:
                if c["variant"] != variant or c["k"] != k or c["cap_draw"] != 0:
                    continue
                cap = f"rho = {c['param']}" if c["cap_mode"] == "ratio" else f"uniform c = {c['param']}"
                a = c.get("mean_alternatives_per_tied_paper") if k == 1 else c.get("mean_optional_reviewers_per_tied_paper")
                print(f"| {cap} | {c['papers_kept']} / {c['papers_dropped']} | {c['reviewers_with_capacity']} | {c['admissible_pairs_E']} | "
                      f"{c['capacity_over_demand']} | {fmt(c.get('W_star'))} | {fmt(c.get('tied_papers_D'))} | {fmt(c.get('share_tied'), True)} | "
                      f"{fmt(a)} | {fmt(c.get('pairs_in_some_optimum'))} | {fmt(c.get('near_tie_pairs_gap_1'))} | {c['lp_time_s']} | "
                      f"{fmt(c.get('cbc_time_s'))} ({c.get('cbc_status')}) |")
            rs = [c for c in C if c["variant"] == variant and c["k"] == k and c["cap_mode"] == "ratio"]
            print(f"\nCapacity draws (5 per rho): W*, abs(D)/n per draw\n")
            print("| rho | feasible draws | W* per draw | abs(D)/n per draw |")
            print("|---|---|---|---|")
            for rho in (1.0, 1.2, 1.5):
                d = [c for c in rs if c["param"] == rho]
                print(f"| {rho} | {sum(c['feasible'] for c in d)} / {len(d)} | {', '.join(fmt(c.get('W_star')) for c in d)} | "
                      f"{', '.join(fmt(c.get('share_tied'), True) for c in d)} |")
    print("\n#### Exactness checks (configurations with draw 0)\n")
    print("| variant | k | capacity | gap histogram (pairs not in x*) | pairs tested (random + all pairs of papers) | LP re-solves | test says in some optimum | restricted values = W* - 1 | non-integral LP values | mismatches vs flow gaps | CBC fix-resolve (gaps; mismatches; mean s) | time s |")
    print("|" + "---|" * 12)
    for c in C:
        f = c.get("fix_resolve_sample")
        if not f:
            continue
        cap = f"rho = {c['param']}" if c["cap_mode"] == "ratio" else f"c = {c['param']}"
        g = c["gap_hist_pairs_not_in_reference"]
        gh = "; ".join(f"{kk}: {vv}" for kk, vv in g.items())
        cb = c.get("cbc_fix_resolve_subsample")
        cbs = f"{cb['gaps']}; {cb['mismatches']}; {cb['mean_time_s']}" if cb else "not run"
        print(f"| {c['variant']} | {c['k']} | {cap} | {gh} | {f['pairs_tested']} ({f['random_pairs']} + {f['papers_fully_tested']} papers) | "
              f"{f['lp_resolves']} | {f['pairs_in_some_optimum_by_test']} | {f['restricted_values_equal_Wstar_minus_1']} | "
              f"{f['nonintegral_restricted_lp_values']} | {f['mismatches_with_flow_gaps']} | {cbs} | {f['time_s']} |")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge_and_tables()
    else:
        main()
