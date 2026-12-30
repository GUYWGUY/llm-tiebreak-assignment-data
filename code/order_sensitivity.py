"""Sensitivity of Algorithm 1 to the processing order of the tied groups, from the logged rankings of 2026-12-09 (no model call).

For each of the six base runs per year:
  fixed   the order used in the paper (increasing identifier); must reproduce private/runs_final exactly in its first-choice share
  random  N_ORD random processing orders of the same rankings
  best    the largest number of first choices that any optimal assignment can give
  chance  Algorithm 1 with uniformly random rankings of the same candidates, in the fixed order
Each solve is a linear assignment problem on supervisor slots with the lexicographic weights of the paper.
Writes results/llm_final/order_sensitivity.json (aggregates only).
"""
import json, pathlib, random, sys, types
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import linear_sum_assignment as lsa
sys.modules.setdefault("pulp", types.ModuleType("pulp"))
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "code"))
import llm_experiment as L
N_ORD, N_CH = 100, 20
BAD = -10**9
J = lambda p: json.load(open(p, encoding="utf-8"))

class Inst:
    def __init__(s, y):
        G, S, A, s.tied, r = L.load_year(y)
        s.ext = [c for c in S if S[c]["ext"]][0]
        s.gs = [g for g in G if G[g]["tags"]]; s.gi = {g: i for i, g in enumerate(s.gs)}
        F = [c for c in S if not S[c]["ext"] and S[c]["cap"] > 0]
        s.slots = [c for c in F for _ in range(S[c]["cap"])] + [s.ext] * len(s.gs)
        s.col = {c: [j for j, d in enumerate(s.slots) if d == c] for c in set(s.slots)}
        w = lambda g, c: len(G[g]["tags"] & S[c]["tags"])
        M = sum(max([w(g, c) for c in F] or [0]) for g in s.gs) + 1
        s.W = np.array([[0 if c == s.ext else (M + w(g, c) if w(g, c) else BAD) for c in s.slots] for g in s.gs], dtype=np.int64)
        a, b = lsa(s.W, maximize=True); s.opt = int(s.W[a, b].sum())
        s.order = L.order_of(y, s.tied)
    def value(s, fixed):
        rows, used, tot = set(range(len(s.gs))), {}, 0
        cols = set(range(len(s.slots)))
        for g, c in fixed.items():
            k = used.get(c, 0)
            if k >= len(s.col[c]): return None
            j = s.col[c][k]; used[c] = k + 1; cols.discard(j); rows.discard(s.gi[g]); tot += int(s.W[s.gi[g], j])
        r, c = sorted(rows), sorted(cols); m = s.W[np.ix_(r, c)]; a, b = lsa(m, maximize=True)
        return tot + int(m[a, b].sum())
    def alg1(s, rank, order):
        fix = {}
        for g in order:
            for c in rank[g] + ([s.ext] if s.ext in s.tied[g] else []):
                if s.value({**fix, g: c}) == s.opt: fix[g] = c; break
            else: raise AssertionError(g)
        return fix
    def best(s, rank):
        K = 1000; m = s.W * K
        for g in s.tied:
            for j in s.col[rank[g][0]]: m[s.gi[g], j] += 1
        a, b = lsa(m, maximize=True); v = int(m[a, b].sum()); assert v // K == s.opt; return v % K

def year(y):
    I = Inst(y); n = len(I.tied); out = {"fixed": [], "random": [], "best": [], "chance": []}; dist = {g: {} for g in I.tied}; agree = []
    cand = {t["group_id"]: t["candidates"] for t in J(ROOT / f"private/tasks_final/task_{y}_P1_r1.json")["tasks"]}
    sh = lambda f, r: sum(f[g] == r[g][0] for g in I.tied) / n
    tops = []
    for v in ("P1", "P2"):
        for k in (1, 2, 3):
            raw = J(ROOT / f"private/tasks_final/rankings/rank_{y}_{v}_r{k}.json")["rankings"]
            rank = {g: [c for c in raw[g] if c in cand[g]] for g in I.tied}
            run = J(ROOT / f"private/runs_final/run_{y}_{v}_r{k}.json")
            f = I.alg1(rank, I.order); assert f == run["assignment_on_tied"], (y, v, k)
            out["fixed"].append(sh(f, rank)); out["best"].append(I.best(rank) / n)
            for g in f: dist[g].setdefault(f[g], 0); dist[g][f[g]] += 1
            tops.append({g: rank[g][0] for g in rank})
            for t in range(N_ORD):
                o = list(I.order); random.Random(f"{y}-{v}-{k}-{t}").shuffle(o); h = I.alg1(rank, o)
                out["random"].append(sh(h, rank)); agree.append(sum(h[g] == f[g] for g in f) / n)
            for t in range(N_CH):
                q = random.Random(f"ch-{y}-{v}-{k}-{t}"); rr = {g: q.sample(cand[g], len(cand[g])) for g in cand}
                out["chance"].append(sh(I.alg1(rr, I.order), rr))
    mu = J(ROOT / "results/llm_final/fixed_lottery.json")[y]["marginals"]
    tv = {g: 0.5 * sum(abs(dist[g].get(c, 0) / 6 - mu[g].get(c, 0)) for c in set(dist[g]) | set(mu[g])) for g in dist}
    mx = max(tv.values()); arg = [(g, max(dist[g], key=dist[g].get)) for g in tv if abs(tv[g] - mx) < 1e-9]
    r = np.array(out["random"])
    return y, {"n_tied": n, "first_choice_share": {k: float(np.mean(x)) for k, x in out.items()}, "random_min_max": [float(r.min()), float(r.max())],
               "agreement_random_vs_fixed_order": float(np.mean(agree)),
               "worst_case_groups_times_ranked_first": [sum(t[g] == c for t in tops) for g, c in arg]}

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: res = dict(ex.map(year, L.YEARS))
    json.dump(res, open(ROOT / "results/llm_final/order_sensitivity.json", "w"), indent=1); print(json.dumps(res, indent=1))
