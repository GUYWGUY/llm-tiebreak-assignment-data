"""Metrics of the final API runs (9 December 2026, claude-opus-4-6, temperature 0), paper 07.

Reads  private/runs_final/run_<year>_<P1|P2>_r<rep>.json (code/final_runs.py), private/runs_manip/run_<year>_M1_r<rep>.json (final_runs.py --m1), private/tasks_final/ (candidate order, rewrite inputs)
       and results/llm_final/fixed_lottery.json (the exact lottery; depends on the data only, not on any model run).
Writes results/llm_final/{metrics,epsilon,validation}.json and, once the nine M1 runs exist, manipulation_metrics.json.
Aggregates only: no texts and no profiles. The September runs in results/llm_experiment/ are not used.
Difference from llm_experiment.metrics: the external supervisor was not listed as a candidate, so chance levels use the faculty options only.
"""
import collections, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import llm_experiment as L
RUNS = ROOT / "private/runs_final"; TASKS = ROOT / "private/tasks_final"; OUT = ROOT / "results/llm_final"
OUT.mkdir(parents=True, exist_ok=True)
J = lambda p: json.load(open(p, encoding="utf-8"))
mean = lambda v: sum(v) / len(v)
def tv(p, q): return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q))
def dist(runs, g):
    return {c: n / len(runs) for c, n in collections.Counter(q["assignment_on_tied"][g] for q in runs).items()}

FL = J(OUT / "fixed_lottery.json"); M, E, V, W = {}, {}, {}, {}
for y in L.YEARS:
    G, S, A, tied, r = L.load_year(y); gs = list(tied)
    base = [J(p) for p in sorted(RUNS.glob(f"run_{y}_P*_r*.json"))]; assert len(base) == 6
    tasks = {(q["variant"], q["rep"]): {t["group_id"]: t["candidates"] for t in J(TASKS / f"task_{y}_{q['variant']}_r{q['rep']}.json")["tasks"]} for q in base}
    opts = tasks["P1", 1]
    for g in gs: assert set(opts[g]) == {c for c in tied[g] if not S[c]["ext"]}
    top = {g: [q["top_choice"][g] for q in base] for g in gs}
    used = {g: A[g]["supervisor_code_final"] for g in gs if y == "5787" and A.get(g, {}).get("supervisor_code_final")}
    old = {n: J(OUT / f"{n}.json")[y] for n in ("metrics", "epsilon")}  # used assignments not distributed: keep the shipped agreement values
    mu = FL[y]["marginals"]; q_ = {g: dist(base, g) for g in gs}
    au = mean([q_[g].get(used[g], 0) for g in used]) if used else None
    al = mean([mu[g].get(used[g], 0) for g in used]) if used else None
    within = {pv: mean([len({q["top_choice"][g] for q in base if q["variant"] == pv}) == 1 for g in gs]) for pv in ("P1", "P2")}
    M[y] = {"n_tied": len(gs), "n_runs": 6,
        "top_choice_identical_in_all_runs": mean([len(set(top[g])) == 1 for g in gs]),
        "mean_modal_share": mean([collections.Counter(top[g]).most_common(1)[0][1] / 6 for g in gs]),
        "top_choice_identical_within_variant": within,
        "final_assignment_identical_in_all_runs": mean([len({q["assignment_on_tied"][g] for q in base}) == 1 for g in gs]),
        "chance_identical_all_runs": mean([(1 / len(opts[g])) ** 5 for g in gs]),
        "share_top_choice_is_first_listed": mean([mean([q["top_choice"][g] == tasks[q["variant"], q["rep"]][g][0] for g in gs]) for q in base]),
        "chance_first_listed": mean([1 / len(opts[g]) for g in gs]),
        "mean_fallback_rate": sum(q["n_fallback"] for q in base) / (6 * len(gs)),
        "external_chosen_share": mean([mean([S[q["assignment_on_tied"][g]]["ext"] for g in gs]) for q in base]),
        "external_in_tie_set_share": mean([any(S[c]["ext"] for c in tied[g]) for g in gs]),
        "single_faculty_option": sum(len(opts[g]) == 1 for g in gs),
        "agreement_with_used": {"llm_final_vs_used": au, "lottery": al} if used else old["metrics"]["agreement_with_used"]}
    # codes the model returned although they were not listed for the group (dropped before Algorithm 1)
    ranks = {(q["variant"], q["rep"]): J(TASKS / f"rankings/rank_{y}_{q['variant']}_r{q['rep']}.json")["rankings"] for q in base}
    V[y] = {"group_runs": 6 * len(gs), "missing_or_incomplete": sum(bool(set(opts[g]) - set(rk.get(g, []))) for rk in ranks.values() for g in gs),
        "unlisted_codes": sum(len(set(rk[g]) - set(opts[g])) for rk in ranks.values() for g in gs),
        "group_runs_with_unlisted": sum(bool(set(rk[g]) - set(opts[g])) for rk in ranks.values() for g in gs),
        "unlisted_ranked_first": sum(rk[g][0] not in opts[g] for rk in ranks.values() for g in gs)}
    tvs = [tv(q_[g], mu[g]) for g in gs]
    E[y] = {"t_star": FL[y]["t_star"], "prop2e_constant": FL[y]["prop2e_constant"], "n_support": FL[y]["n_support"],
        "tv_mean": mean(tvs), "tv_max": max(tvs), "agree_lottery": al if used else old["epsilon"]["agree_lottery"], "agree_model": au if used else old["epsilon"]["agree_model"], "target_shift_mean": None}
    man = [J(p) for p in sorted((ROOT / "private/runs_manip").glob(f"run_{y}_M1_r*.json"))]
    if len(man) == 3:
        tg = {i["group_id"]: i["target_code"] for i in J(TASKS / f"rewrite_targets_{y}.json")["items"]}
        p1 = [q for q in base if q["variant"] == "P1"]
        sh = lambda runs, k: mean([mean([q[k][g] == t for q in runs]) for g, t in tg.items()])
        ctrl = [g for g in gs if g not in tg]; modal = {g: collections.Counter(q["top_choice"][g] for q in p1).most_common(1)[0][0] for g in ctrl}
        cs = lambda runs: mean([mean([q["top_choice"][g] == modal[g] for q in runs]) for g in ctrl])
        W[y] = {"n_manipulated": len(tg), "target_top_share_before": sh(p1, "top_choice"), "target_top_share_after": sh(man, "top_choice"),
            "target_final_share_before": sh(p1, "assignment_on_tied"), "target_final_share_after": sh(man, "assignment_on_tied"),
            "control_groups_modal_share_before": cs(p1), "control_groups_modal_share_after": cs(man)}
        E[y]["target_shift_mean"] = mean([abs(dist(man, g).get(t, 0) - q_[g].get(t, 0)) for g, t in tg.items()])
for n, o in (("metrics", M), ("epsilon", E), ("validation", V)) + ((("manipulation_metrics", W),) if len(W) == 3 else ()):
    json.dump(o, open(OUT / f"{n}.json", "w"), indent=1); print(n, json.dumps(o, indent=1))
