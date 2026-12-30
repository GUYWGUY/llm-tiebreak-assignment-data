"""Fixed lottery over the optimal set (paper 07, the lottery statement).
For each year: solve the linear program  max t  s.t. x in the optimal face of P (W(x) = W*), x_gs >= t for every
tied group g and every option s in O_g; then decompose the optimal x into a convex combination of integral optimal
assignments (vertices of the face) by repeated vertex extraction. The lottery mu draws each assignment with its weight.
Reports t*, the exact marginals mu_g(s) = x_gs, the number of support points, and the Proposition 2(e) constant
max_g (1 - min_s mu_g(s)) = 1 - t*.
Outputs results/rerun/fixed_lottery.json (weights, marginals, checks).
The optimal lottery is not unique. The one used in the paper is results/llm_final/fixed_lottery.json; a rerun gives the same t*
but may give other weights, so it is written to a separate folder.
"""
import json, pathlib, sys
from fractions import Fraction as Fr
import pulp
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from llm_experiment import load_year, YEARS, RES

EPS = 1e-7

def instance(G, S):
    F = [s for s in S.values() if not s["ext"] and s["cap"] > 0]; f = [c for c, s in S.items() if s["ext"]][0]
    adm = {gid: [s["supervisor_code"] for s in F if g["tags"] & s["tags"]] + [f] for gid, g in G.items() if g["tags"]}
    B = sum(max([len(G[gid]["tags"] & S[c]["tags"]) for c in adm[gid] if c != f] or [0]) for gid in adm); M = B + 1
    w = {(gid, c): (M + len(G[gid]["tags"] & S[c]["tags"])) if c != f else 0 for gid in adm for c in adm[gid]}
    cap = {s["supervisor_code"]: s["cap"] for s in F}
    return adm, w, cap, f

def lp(adm, w, cap, f, integral=False, W_star=None, zero=(), tight=(), maximin=None):
    P = pulp.LpProblem("m", pulp.LpMaximize)
    x = {e: pulp.LpVariable(f"x_{e[0]}_{e[1]}", lowBound=0, cat="Binary" if integral else "Continuous") for e in w}
    for gid in adm: P += pulp.lpSum(x[gid, c] for c in adm[gid]) == 1
    for s, c in cap.items():
        row = pulp.lpSum(x[gid, s] for gid in adm if s in adm[gid])
        P += (row == c) if s in tight else (row <= c)
    for e in zero: P += x[e] == 0
    if W_star is not None: P += pulp.lpSum(w[e] * x[e] for e in w) == W_star
    if maximin is not None:
        t = pulp.LpVariable("t", lowBound=0, upBound=1)
        for e in maximin: P += x[e] >= t
        P += t
    else:
        P += pulp.lpSum(w[e] * x[e] for e in w)
    P.solve(pulp.PULP_CBC_CMD(msg=0))
    assert pulp.LpStatus[P.status] == "Optimal", pulp.LpStatus[P.status]
    return pulp.value(P.objective), {e: (v.value() or 0.0) for e, v in x.items()}

def fixed_lottery(G, S, tied):
    adm, w, cap, f = instance(G, S)
    W_star, x0 = lp(adm, w, cap, f, integral=True)
    W_star = round(W_star)
    pairs = [(g, s) for g in tied for s in tied[g]]
    if not pairs: raise ValueError("no tied group: the optimal set is a single assignment and the max-min lottery is undefined (the lottery statement assumes D nonempty)")
    t_star, x = lp(adm, w, cap, f, W_star=W_star, maximin=pairs)
    # rationalise the LP point exactly (the face is rational; small denominators suffice on these instances) and decompose
    for D in (1000, 10000, 100000, 10**6, 10**7):
        xr = {e: Fr(v).limit_denominator(D) for e, v in x.items()}
        if all(v >= 0 for v in xr.values()) and all(sum(xr[g, c] for c in adm[g]) == 1 for g in adm) \
           and all(sum(xr[g, s] for g in adm if s in adm[g]) <= cap[s] for s in cap) and sum(w[e] * xr[e] for e in w) == W_star: break
    else:
        raise RuntimeError("no exact rationalisation of the LP point")
    x = xr; t_star = min(x[e] for e in pairs)
    weights = []; rest = dict(x); total = Fr(1)
    for it in range(len(w) + len(cap) + 5):
        zero = [e for e, v in rest.items() if v == 0]
        rows = {s: sum(rest[gid, s] for gid in adm if s in adm[gid]) for s in cap}
        tight = [s for s in cap if rows[s] == cap[s]]
        _, y = lp(adm, w, cap, f, integral=True, W_star=W_star, zero=zero, tight=tight)
        y = {e: int(round(v)) for e, v in y.items()}
        supp = [e for e, v in y.items() if v == 1]
        lam = min(rest[e] for e in supp)
        for s in cap:
            ry = sum(y[gid, s] for gid in adm if s in adm[gid])
            if s not in tight and ry < cap[s]: lam = min(lam, (cap[s] - rows[s]) / (cap[s] - ry))
        assert 0 < lam <= 1
        weights.append((total * lam, {g: s for (g, s) in supp}))
        if lam == 1: break
        rest = {e: (rest[e] - lam * y[e]) / (1 - lam) for e in rest}; total *= (1 - lam)
        assert all(v >= 0 for v in rest.values())
    else:
        raise RuntimeError("decomposition did not terminate")
    wsum = sum(wt for wt, _ in weights); assert wsum == 1, wsum
    # checks: every support point optimal and feasible; marginals reproduce x
    marg = {g: {s: Fr(0) for s in tied[g]} for g in tied}
    for wt, asg in weights:
        assert sum(w[g, asg[g]] for g in asg) == W_star
        for g in tied: marg[g][asg[g]] = marg[g].get(asg[g], Fr(0)) + wt
    for g in tied:
        for s in tied[g]: assert marg[g][s] == x[g, s], (g, s, marg[g][s], x[g, s])
    fl = lambda q: float(q)
    return {"W_star": W_star, "t_star": fl(t_star), "t_star_exact": str(t_star), "n_support": len(weights), "prop2e_constant": fl(1 - t_star),
            "weights": [{"weight": fl(wt), "weight_exact": str(wt), "assignment_on_tied": {g: asg[g] for g in tied}} for wt, asg in weights],
            "marginals": {g: {s: fl(v) for s, v in marg[g].items()} for g in tied}, "min_marginal": fl(min(marg[g][s] for g in tied for s in tied[g])),
            "mean_of_group_min": fl(sum(min(marg[g].values()) for g in tied) / len(tied))}

if __name__ == "__main__":
    out = {}
    for year in YEARS:
        G, S, A, tied, r = load_year(year)
        out[year] = fixed_lottery(G, S, tied)
        v = out[year]; print(year, "W*", v["W_star"], "t*", round(v["t_star"], 4), "support", v["n_support"], "min marginal", round(v["min_marginal"], 4), "1-t*", round(v["prop2e_constant"], 4))
    json.dump(out, open(RES / "fixed_lottery.json", "w"), indent=1)
