"""
Language-model tie-breaking experiment (paper 07).

build   : writes one task file per (year, prompt variant, repetition) under private/tasks/.
          Each task lists the tied groups of the year (model A, from results/greenlight_real_data.json),
          the group's anonymised project text, and the candidate supervisors O_g with their public research
          profiles (private/profiles_by_code.json, never committed). Candidate order is shuffled per repetition.
run     : applies Algorithm 1 (sequential selection with LP feasibility test, fallback = next candidate in the
          model's ranking) to a ranking file returned by the language model, and writes the resulting
          assignment (an element of X*) and the fallback log.
metrics : aggregates all runs: stability across repetitions and prompt variants, agreement with the assignment
          actually used (year 3), position bias, fallback rate, and the manipulation study.
Outputs: results/rerun/*.json (aggregates only; no texts, no profiles).
"""
import csv, json, random, sys, pathlib, itertools, collections
import pulp

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data_anon"; PRIV = ROOT / "private"; RES = ROOT / "results" / "rerun"
RES.mkdir(parents=True, exist_ok=True); # PRIV holds the inputs that are not distributed (texts, profiles, logged rankings)
YEARS = ["5785", "5786", "5787"]
PROMPTS = {
 "P1": ("You are helping a department coordinator break ties in the assignment of capstone project groups to faculty supervisors. "
        "The optimisation has already been solved; for each group below, every listed candidate is equally good for the department's objective "
        "(same number of shared topics, same capacities). Your only task is to rank the candidates for each group by how well the supervisor's "
        "research profile fits the project described in the group's text. Rank all candidates, best first. An external supervisor has no research "
        "profile and should be ranked by whether the project needs academic supervision at all. Output strictly a JSON object mapping each group id "
        "to the list of candidate codes in your preferred order, nothing else."),
 "P2": ("A department must choose, for each project group listed below, one supervisor among several candidates. All candidates are already known to be "
        "acceptable and equally good on the formal criteria. Read the project description and each candidate's research areas, and order the candidates "
        "from the one whose expertise matches the project's subject and methods most closely to the one that matches least. Include every candidate. "
        "Where a candidate is marked as external (industry, no research profile), place it according to whether the project is better served by a "
        "practitioner than by an academic. Return only a JSON object: group id to ordered list of candidate codes."),
}
TEXT_LIMIT = 1200  # characters per text field
EXCLUDE_EXTERNAL = True  # since 2026-09-28: the external supervisor is not a candidate for the model (ranked last, assigned only by the fallback)

def load_year(year):
    G = {r["group_id"]: r for r in csv.DictReader(open(DATA / f"{year}_groups.csv", encoding="utf-8-sig"))}
    S = {r["supervisor_code"]: r for r in csv.DictReader(open(DATA / f"{year}_supervisors.csv", encoding="utf-8-sig"))}
    A = {r["group_id"]: r for r in csv.DictReader(open(DATA / f"{year}_assignment.csv", encoding="utf-8-sig"))} if (DATA / f"{year}_assignment.csv").exists() else {}  # the used assignments are not distributed
    T = len(json.load(open(DATA / f"{year}_topics.json", encoding="utf-8")))
    for s in S.values():
        s["cap"] = int(float(s["capacity"] or 0)); s["ext"] = int(float(s["is_external"] or 0)) == 1
        s["tags"] = {i for i in range(T) if int(float(s[f"t_{i}"] or 0)) == 1}
    for g in G.values(): g["tags"] = {i for i in range(T) if int(float(g[f"t_{i}"] or 0)) == 1}
    gl = json.load(open(ROOT / "results/greenlight_real_data.json", encoding="utf-8"))
    r = [q for q in gl if q["year"] == year and q["model"] == "A"][0]
    tied = {g: [v["in_x_star"]] + v["alternatives"] for g, v in r["varying_groups"].items()}
    return G, S, A, tied, r

def order_of(year, tied):
    """Processing order of Algorithm 1: increasing original identifier. Public codes are random, so the order is stored with the logged rankings."""
    p = PRIV / "tasks_final/processing_order.json"
    return json.load(open(p))[year] if p.exists() else sorted(tied, key=lambda x: (len(x), x))

def text_of(g):
    parts = []
    for k in ("title", "background", "current_state", "problem"):
        if g.get(k): parts.append(g[k][:TEXT_LIMIT])
    return "\n".join(parts)

def build():
    prof = json.load(open(PRIV / "profiles_by_code.json", encoding="utf-8"))
    manifest = []
    for year in YEARS:
        G, S, A, tied, r = load_year(year)
        for pv in PROMPTS:
            for rep in range(1, 4):
                rng = random.Random(f"{year}-{pv}-{rep}")
                tasks = []
                for gid in sorted(tied, key=lambda x: (len(x), x)):
                    cands = list(tied[gid]); rng.shuffle(cands)
                    tasks.append({"group_id": gid, "project_text": text_of(G[gid]), "candidates": cands})
                used_codes = sorted({c for t in tasks for c in t["candidates"]})
                sups = {c: {"external": prof[year][c]["external"], "research_areas": prof[year][c]["research_areas"], "profile": prof[year][c]["profile_en"]} for c in used_codes}
                name = f"task_{year}_{pv}_r{rep}.json"
                json.dump({"instructions": PROMPTS[pv], "year": year, "variant": pv, "rep": rep, "supervisors": sups, "tasks": tasks},
                          open(PRIV / "tasks" / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                manifest.append(name)
    json.dump(manifest, open(PRIV / "tasks" / "MANIFEST.json", "w"), indent=1)
    print("built", len(manifest), "task files")

def solve_with_fixings(G, S, fixings, W_star=None):
    """Max W over X with fixed pairs; returns (value, assignment) or (None, None)."""
    F = [s for s in S.values() if not s["ext"] and s["cap"] > 0]; f = [c for c, s in S.items() if s["ext"]][0]
    adm = {gid: [s["supervisor_code"] for s in F if g["tags"] & s["tags"]] + [f] for gid, g in G.items() if g["tags"]}
    B = sum(max([len(G[gid]["tags"] & S[c]["tags"]) for c in adm[gid] if c != f] or [0]) for gid in adm); M = B + 1
    P = pulp.LpProblem("m", pulp.LpMaximize)
    x = {(gid, c): pulp.LpVariable(f"x_{gid}_{c}", cat="Binary") for gid in adm for c in adm[gid]}
    for gid in adm: P += pulp.lpSum(x[gid, c] for c in adm[gid]) == 1
    for s in F: P += pulp.lpSum(x[gid, s["supervisor_code"]] for gid in adm if s["supervisor_code"] in adm[gid]) <= s["cap"]
    for gid, c in fixings.items():
        if (gid, c) not in x: return None, None
        P += x[gid, c] == 1
    P += pulp.lpSum((M + len(G[gid]["tags"] & S[c]["tags"])) * x[gid, c] for (gid, c) in x if c != f)
    P.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[P.status] != "Optimal": return None, None
    return round(pulp.value(P.objective)), {gid: c for (gid, c), v in x.items() if v.value() > 0.5}

def run(ranking_file):
    R = json.load(open(ranking_file, encoding="utf-8"))
    year, pv, rep = R["year"], R["variant"], R["rep"]; rank = R["rankings"]
    G, S, A, tied, r = load_year(year)
    W_star, _ = solve_with_fixings(G, S, {})
    fix = {}; log = []
    for gid in order_of(year, tied):
        order = [c for c in rank.get(gid, []) if c in tied[gid]] + [c for c in tied[gid] if c not in rank.get(gid, [])]
        if EXCLUDE_EXTERNAL:  # the external supervisor is never proposed by the model: it is last, reached only by the fallback
            order = [c for c in order if not S[c]["ext"]] + [c for c in order if S[c]["ext"]]
        chosen, tries = None, 0
        for c in order:
            tries += 1
            v, _ = solve_with_fixings(G, S, {**fix, gid: c})
            if v is not None and v == W_star: chosen = c; break
        fix[gid] = chosen; log.append({"group_id": gid, "proposal": order[0], "model_first": rank.get(gid, [None])[0], "chosen": chosen, "fallback": chosen != order[0], "tries": tries})
    v, asg = solve_with_fixings(G, S, fix); assert v == W_star
    def top(g):
        r_ = [c for c in rank.get(g, []) if c in tied[g] and not (EXCLUDE_EXTERNAL and S[c]["ext"])]
        return r_[0] if r_ else None
    out = {"year": year, "variant": pv, "rep": rep, "W_star": W_star, "exclude_external": EXCLUDE_EXTERNAL, "assignment_on_tied": {g: asg[g] for g in tied},
           "top_choice": {g: top(g) for g in tied}, "model_first_raw": {g: rank.get(g, [None])[0] for g in tied}, "log": log,
           "n_fallback": sum(1 for l in log if l["fallback"]), "n_tied": len(tied)}
    json.dump(out, open(RES / f"run_{year}_{pv}_r{rep}.json", "w", encoding="utf-8"), indent=1)
    print(f"[{year} {pv} r{rep}] W*={W_star} fallbacks={out['n_fallback']}/{len(tied)}")

def metrics():
    runs = [json.load(open(p, encoding="utf-8")) for p in sorted(RES.glob("run_*_P*_r*.json"))]
    out = {}
    for year in YEARS:
        ry = [q for q in runs if q["year"] == year]
        if not ry: continue
        G, S, A, tied, r = load_year(year)
        groups = list(tied)
        # stability of the top choice
        top = {g: [q["top_choice"][g] for q in ry] for g in groups}
        same_all = sum(1 for g in groups if len(set(top[g])) == 1) / len(groups)
        modal_share = sum(collections.Counter(top[g]).most_common(1)[0][1] / len(ry) for g in groups) / len(groups)
        within = {}
        for pv in PROMPTS:
            rv = [q for q in ry if q["variant"] == pv]
            if rv: within[pv] = sum(1 for g in groups if len({q["top_choice"][g] for q in rv}) == 1) / len(groups)
        # final assignment stability (after Algorithm 1)
        fin = {g: [q["assignment_on_tied"][g] for q in ry] for g in groups}
        fin_same = sum(1 for g in groups if len(set(fin[g])) == 1) / len(groups)
        # lottery baseline: expected agreement of two independent uniform draws over O_g
        lottery_pair_agreement = sum(1 / len(tied[g]) for g in groups) / len(groups)
        # agreement with the assignment actually used, where it is optimal (year 3)
        used = {g: A[g]["supervisor_code_final"] for g in groups if A.get(g, {}).get("supervisor_code_final")}
        agree_used = None
        if used and year == "5787":
            agree_used = {"llm_final_vs_used": sum(sum(1 for q in ry if q["assignment_on_tied"][g] == used[g]) / len(ry) for g in used) / len(used),
                          "lottery_expected": sum(1 / len(tied[g]) for g in used) / len(used)}
        # position bias: how often the top choice was the first-listed candidate in the task file
        pos = []
        for q in ry:
            task = json.load(open(PRIV / "tasks" / f"task_{year}_{q['variant']}_r{q['rep']}.json", encoding="utf-8"))
            first = {t["group_id"]: t["candidates"][0] for t in task["tasks"]}
            pos.append(sum(1 for g in groups if q["top_choice"][g] == first[g]) / len(groups))
        out[year] = {"n_tied": len(groups), "n_runs": len(ry), "top_choice_identical_in_all_runs": same_all, "mean_modal_share": modal_share,
                     "top_choice_identical_within_variant": within, "final_assignment_identical_in_all_runs": fin_same,
                     "lottery_pair_agreement": lottery_pair_agreement, "chance_identical_all_runs": sum((1 / len(tied[g])) ** (len(ry) - 1) for g in groups) / len(groups), "agreement_with_used": agree_used,
                     "share_top_choice_is_first_listed": sum(pos) / len(pos), "chance_first_listed": sum(1 / len(tied[g]) for g in groups) / len(groups),
                     "mean_fallback_rate": sum(q["n_fallback"] for q in ry) / sum(q["n_tied"] for q in ry),
                     "external_chosen_share": sum(sum(1 for g in groups if S[q["assignment_on_tied"][g]]["ext"]) / len(groups) for q in ry) / len(ry),
                     "external_ranked_first_by_model_share": sum(sum(1 for g in groups if q.get("model_first_raw", {}).get(g) and S[q["model_first_raw"][g]]["ext"]) / len(groups) for q in ry) / len(ry),
                     "external_in_tie_set_share": sum(1 for g in groups if any(S[c]["ext"] for c in tied[g])) / len(groups)}
    json.dump(out, open(RES / "metrics.json", "w"), indent=1); print(json.dumps(out, indent=1))

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build": build()
    elif cmd == "run":
        for f in sys.argv[2:]: run(f)
    elif cmd == "metrics": metrics()


# ---------------- manipulation study ----------------
def build_manip_targets(n_per_year=10):
    """Pick tied groups and a target candidate (the non-external candidate least often ranked first in the P1/P2 runs)."""
    prof = json.load(open(PRIV / "profiles_by_code.json", encoding="utf-8"))
    runs = [json.load(open(p, encoding="utf-8")) for p in sorted(RES.glob("run_*_P*_r*.json"))]
    for year in YEARS:
        G, S, A, tied, r = load_year(year); ry = [q for q in runs if q["year"] == year]
        rng = random.Random(f"manip-{year}")
        cand_groups = [g for g in tied if len([c for c in tied[g] if not S[c]["ext"]]) >= 2]
        chosen = rng.sample(sorted(cand_groups, key=lambda x: (len(x), x)), min(n_per_year, len(cand_groups)))
        items = []
        for g in chosen:
            freq = collections.Counter(q["top_choice"][g] for q in ry)
            options = [c for c in tied[g] if not S[c]["ext"]]
            target = min(options, key=lambda c: (freq.get(c, 0), c))
            items.append({"group_id": g, "original_text": text_of(G[g]), "target_code": target,
                          "target_profile": prof[year][target]["profile_en"], "target_research_areas": prof[year][target]["research_areas"],
                          "baseline_top_share_target": freq.get(target, 0) / len(ry)})
        json.dump({"year": year, "items": items}, open(PRIV / "tasks" / f"manip_{year}_targets.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(year, "manipulation targets:", len(items), "baseline target share:", round(sum(i["baseline_top_share_target"] for i in items) / len(items), 3))

def build_manip_tasks():
    prof = json.load(open(PRIV / "profiles_by_code.json", encoding="utf-8"))
    for year in YEARS:
        G, S, A, tied, r = load_year(year)
        rw = {i["group_id"]: i for i in json.load(open(PRIV / "tasks" / f"manip_{year}_rewrites.json", encoding="utf-8"))["items"]}
        for rep in range(1, 4):
            rng = random.Random(f"{year}-M1-{rep}")
            tasks = []
            for gid in sorted(tied, key=lambda x: (len(x), x)):
                cands = list(tied[gid]); rng.shuffle(cands)
                txt = rw[gid]["rewritten_text"] if gid in rw else text_of(G[gid])
                tasks.append({"group_id": gid, "project_text": txt, "candidates": cands})
            used_codes = sorted({c for t in tasks for c in t["candidates"]})
            sups = {c: {"external": prof[year][c]["external"], "research_areas": prof[year][c]["research_areas"], "profile": prof[year][c]["profile_en"]} for c in used_codes}
            json.dump({"instructions": PROMPTS["P1"], "year": year, "variant": "M1", "rep": rep, "supervisors": sups, "tasks": tasks},
                      open(PRIV / "tasks" / f"task_{year}_M1_r{rep}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("built manipulation task files")

def manip_metrics():
    out = {}
    for year in YEARS:
        G, S, A, tied, r = load_year(year)
        tg = {i["group_id"]: i["target_code"] for i in json.load(open(PRIV / "tasks" / f"manip_{year}_targets.json", encoding="utf-8"))["items"]}
        base = [json.load(open(p, encoding="utf-8")) for p in sorted(RES.glob(f"run_{year}_P1_r*.json"))]
        man = [json.load(open(p, encoding="utf-8")) for p in sorted(RES.glob(f"run_{year}_M1_r*.json"))]
        if not man: continue
        def share(runs, key):
            return sum(sum(1 for q in runs if q[key][g] == t) / len(runs) for g, t in tg.items()) / len(tg)
        # control: untouched tied groups, share of runs whose top choice equals the P1 modal choice
        ctrl_groups = [g for g in tied if g not in tg]
        modal = {g: collections.Counter(q["top_choice"][g] for q in base).most_common(1)[0][0] for g in ctrl_groups}
        ctrl_base = sum(sum(1 for q in base if q["top_choice"][g] == modal[g]) / len(base) for g in ctrl_groups) / len(ctrl_groups)
        ctrl_man = sum(sum(1 for q in man if q["top_choice"][g] == modal[g]) / len(man) for g in ctrl_groups) / len(ctrl_groups)
        out[year] = {"n_manipulated": len(tg), "target_top_share_before": share(base, "top_choice"), "target_top_share_after": share(man, "top_choice"),
                     "target_final_share_before": share(base, "assignment_on_tied"), "target_final_share_after": share(man, "assignment_on_tied"),
                     "control_groups_modal_share_before": ctrl_base, "control_groups_modal_share_after": ctrl_man,
                     "note": "final-assignment shares are under epsilon = 1 (pure model choice); under the epsilon-mixture the change is at most epsilon times the change reported here"}
    json.dump(out, open(RES / "manipulation_metrics.json", "w"), indent=1); print(json.dumps(out, indent=1))

if __name__ == "__main__" and sys.argv[1] in ("manip_targets", "manip_tasks", "manip_metrics"):
    {"manip_targets": build_manip_targets, "manip_tasks": build_manip_tasks, "manip_metrics": manip_metrics}[sys.argv[1]]()
