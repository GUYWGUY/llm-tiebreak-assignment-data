"""Counts for the assignments actually used: pairs sharing no topic, supervisors over capacity, unassigned groups (paper 07)."""
import csv, json, pathlib, collections
ROOT = pathlib.Path(__file__).resolve().parents[1]; DATA = ROOT / "data_anon"
out = {}
for year in ["5785", "5786", "5787"]:
    T = len(json.load(open(DATA / f"{year}_topics.json", encoding="utf-8")))
    G = {r["group_id"]: r for r in csv.DictReader(open(DATA / f"{year}_groups.csv", encoding="utf-8-sig")) if int(float(r["n_topics"] or 0)) > 0}
    S = {r["supervisor_code"]: r for r in csv.DictReader(open(DATA / f"{year}_supervisors.csv", encoding="utf-8-sig"))}
    A = {r["group_id"]: r["supervisor_code_final"] for r in csv.DictReader(open(DATA / f"{year}_assignment.csv", encoding="utf-8-sig"))}
    tags = lambda r: {i for i in range(T) if int(float(r[f"t_{i}"] or 0)) == 1}
    unassigned = [g for g in G if not A.get(g)]
    nooverlap = [g for g in G if A.get(g) and int(float(S[A[g]]["is_external"] or 0)) == 0 and not (tags(G[g]) & tags(S[A[g]]))]
    load = collections.Counter(A[g] for g in G if A.get(g))
    over = [s for s, n in load.items() if int(float(S[s]["is_external"] or 0)) == 0 and n > int(float(S[s]["capacity"] or 0))]
    out[year] = {"n_groups": len(G), "unassigned": len(unassigned), "pairs_no_shared_topic": len(nooverlap), "supervisors_over_capacity": len(over)}
json.dump(out, open(ROOT / "results/used_assignment_check.json", "w"), indent=1); print(json.dumps(out))
