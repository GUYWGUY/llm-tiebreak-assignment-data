"""
Green light on real data (paper 07). For each year and each of two models, compute:
  - the optimal stage vector (lexicographic stages),
  - the set of groups whose supervisor varies across optimal assignments ("varying groups"),
    by fix-and-resolve (one lexicographic solve per admissible (group, supervisor) pair),
  - a capped enumeration of optimal assignments (no-good cuts),
  - where the assignment actually used sits relative to the optimum.
Model A ("shared tags"): stages = [max #groups at faculty, max total shared tags]. Faculty pair admissible iff shared>=1 and cap>0.
Model B ("operational 5787"): affinity = 0.5*coverage + 0.2*precision + 0.3*jaccard; stages = [cardinality, maximin, utilitarian, balance].
External supervisor: unbounded capacity, always admissible, contributes 0 to score stages.
Solver: CBC via PuLP. Tolerance 1e-6 on stage values.
"""
import csv, json, sys, time, itertools, math
from pathlib import Path
import pulp
ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT/"data_anon"; OUT = ROOT/"results"; OUT.mkdir(exist_ok=True)
TOL = 1e-6; ENUM_CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 200
SKIP_ENUM = ENUM_CAP <= 1
YEARS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["5785","5786","5787"]
MODELS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["A","B"]

def load(year):
    T = len(json.load(open(DATA/f"{year}_topics.json", encoding="utf-8")))
    G = [r for r in csv.DictReader(open(DATA/f"{year}_groups.csv", encoding="utf-8-sig")) if int(float(r["n_topics"] or 0)) > 0]
    S = list(csv.DictReader(open(DATA/f"{year}_supervisors.csv", encoding="utf-8-sig")))
    A = {r["group_id"]: r for r in csv.DictReader(open(DATA/f"{year}_assignment.csv", encoding="utf-8-sig"))} if (DATA/f"{year}_assignment.csv").exists() else {}  # the used assignments are not distributed
    for s in S:
        s["cap"] = int(float(s["capacity"] or 0)); s["ext"] = int(float(s["is_external"] or 0)) == 1
        s["tags"] = {i for i in range(T) if int(float(s[f"t_{i}"] or 0)) == 1}
    for g in G: g["tags"] = {i for i in range(T) if int(float(g[f"t_{i}"] or 0)) == 1}
    return G, S, A

def scores(G, S):
    sh, aff = {}, {}
    for g in G:
        for s in S:
            inter = len(g["tags"] & s["tags"]); sh[g["group_id"], s["supervisor_code"]] = inter
            cov = inter/len(g["tags"]) if g["tags"] else 0; prec = inter/len(s["tags"]) if s["tags"] else 0
            jac = inter/len(g["tags"] | s["tags"]) if (g["tags"] | s["tags"]) else 0
            aff[g["group_id"], s["supervisor_code"]] = 0.5*cov + 0.2*prec + 0.3*jac
    return sh, aff

class Instance:
    def __init__(self, G, S, model):
        self.G, self.S, self.model = G, S, model
        self.sh, self.aff = scores(G, S)
        self.ext = [s["supervisor_code"] for s in S if s["ext"]]
        assert len(self.ext) == 1, "exactly one external supervisor expected"; self.f = self.ext[0]
        self.fac = [s for s in S if not s["ext"] and s["cap"] > 0]
        self.adm = {}  # admissible supervisors per group
        for g in G:
            gid = g["group_id"]
            self.adm[gid] = [s["supervisor_code"] for s in self.fac if self.sh[gid, s["supervisor_code"]] >= 1] + [self.f]
        self.val = self.sh if model == "A" else self.aff
        self.stages = ["cardinality", "utilitarian"] if model == "A" else ["cardinality", "maximin", "utilitarian", "balance"]
        self.sense = {"cardinality": 1, "maximin": 1, "utilitarian": 1, "balance": -1}  # 1 max, -1 min

    def solve(self, fixed=None, nogood=None, upto=None):
        """Lexicographic solve. fixed: dict gid->sid forced. nogood: list of assignments (dict gid->sid) to exclude.
        upto: stop after this many stages (for stage-value comparison). Returns (stage_values, assignment) or (None,None) if infeasible."""
        P = pulp.LpProblem("m", pulp.LpMaximize)
        x = {(gid, sid): pulp.LpVariable(f"x_{gid}_{k}", cat="Binary") for gid in self.adm for k, sid in enumerate(self.adm[gid])}
        for gid in self.adm: P += pulp.lpSum(x[gid, sid] for sid in self.adm[gid]) == 1
        for s in self.fac:
            sid = s["supervisor_code"]; P += pulp.lpSum(x[gid, sid] for gid in self.adm if sid in self.adm[gid]) <= s["cap"]
        if fixed:
            for gid, sid in fixed.items():
                if (gid, sid) not in x: return None, None
                P += x[gid, sid] == 1
        for a in (nogood or []):
            P += pulp.lpSum(x[gid, sid] for gid, sid in a.items() if (gid, sid) in x) <= len(a) - 1
        cap = {s["supervisor_code"]: s["cap"] for s in self.fac}
        vals = []
        for st in self.stages[:upto]:
            if st == "cardinality": expr = pulp.lpSum(x[gid, sid] for (gid, sid) in x if sid != self.f)
            elif st == "utilitarian": expr = pulp.lpSum(self.val[gid, sid]*x[gid, sid] for (gid, sid) in x if sid != self.f)
            elif st == "maximin":
                t = pulp.LpVariable("t", lowBound=0, upBound=1); expr = t
                for gid in self.adm: P += pulp.lpSum(self.val[gid, sid]*x[gid, sid] for sid in self.adm[gid] if sid != self.f) >= t - 1*x[gid, self.f]
            elif st == "balance":
                lmax = pulp.LpVariable("lmax", 0, 10); lmin = pulp.LpVariable("lmin", 0, 10); expr = -(lmax - lmin)
                for sid, c in cap.items():
                    load = pulp.lpSum(x[gid, sid] for gid in self.adm if sid in self.adm[gid]) / c
                    P += lmax >= load; P += lmin <= load
            P.setObjective(expr); P.solve(pulp.PULP_CBC_CMD(msg=0))
            if pulp.LpStatus[P.status] != "Optimal": return None, None
            v = pulp.value(expr); vals.append(v if st != "balance" else -v)
            P += expr >= v - TOL  # lock this stage
        asg = {gid: sid for (gid, sid), var in x.items() if var.value() is not None and var.value() > 0.5}
        return vals, asg

    def stage_vector_of(self, asg):
        """Stage values of a given assignment (no optimisation)."""
        cap = {s["supervisor_code"]: s["cap"] for s in self.fac}; out = []
        for st in self.stages:
            if st == "cardinality": out.append(sum(1 for gid, sid in asg.items() if sid != self.f))
            elif st == "utilitarian": out.append(sum(self.val[gid, sid] for gid, sid in asg.items() if sid != self.f))
            elif st == "maximin": out.append(min([self.val[gid, sid] for gid, sid in asg.items() if sid != self.f] or [0]))
            elif st == "balance":
                loads = [sum(1 for gid, s2 in asg.items() if s2 == sid)/c for sid, c in cap.items()]
                out.append(max(loads) - min(loads))
        return out

def same(v, w): return all(abs(a - b) <= 1e-6 for a, b in zip(v, w))

def analyse(year, model):
    t0 = time.time(); G, S, A = load(year); I = Instance(G, S, model)
    opt, xstar = I.solve()
    # varying groups: fix each admissible alternative and test whether the optimal stage vector survives
    alts = {}; n_solves = 1
    for gid in I.adm:
        for sid in I.adm[gid]:
            if sid == xstar[gid]: continue
            v, _ = I.solve(fixed={gid: sid}); n_solves += 1
            if v is not None and same(v, opt): alts.setdefault(gid, []).append(sid)
    # capped enumeration of optimal assignments
    sols = [xstar]; 
    while len(sols) < ENUM_CAP and not SKIP_ENUM:
        v, a = I.solve(nogood=sols); n_solves += 1
        if v is None or not same(v, opt): break
        sols.append(a)
    # actual assignment
    actual = {gid: A[gid]["supervisor_code_final"] for gid in I.adm if A.get(gid, {}).get("supervisor_code_final")}
    act_feasible = all(sid in I.adm[gid] for gid, sid in actual.items()) and len(actual) == len(I.adm)
    act_vec = I.stage_vector_of(actual) if act_feasible else None
    n_in_tie = sum(1 for gid in alts if gid in actual and actual[gid] != xstar[gid])
    res = {"year": year, "model": model, "n_groups": len(I.adm), "n_faculty_with_capacity": len(I.fac), "faculty_capacity_total": sum(s["cap"] for s in I.fac),
           "stages": I.stages, "optimal_stage_vector": opt, "n_groups_at_external_in_opt": sum(1 for s in xstar.values() if s == I.f),
           "varying_groups": {g: {"in_x_star": xstar[g], "alternatives": a} for g, a in sorted(alts.items(), key=lambda kv: (kv[0].lstrip("u").isdigit() and not kv[0].startswith("u"), int(kv[0].lstrip("u")) if kv[0].lstrip("u").isdigit() else 0, kv[0]))},
           "n_varying_groups": len(alts), "share_varying": len(alts)/len(I.adm),
           "n_optimal_assignments_enumerated": len(sols), "enumeration_capped": len(sols) >= ENUM_CAP,
           "actual": {"n_assigned": len(actual), "feasible_and_complete": act_feasible, "stage_vector": act_vec, "is_optimal": bool(act_vec and same(act_vec, opt)),
                      "n_groups_differing_from_x_star": sum(1 for gid, sid in actual.items() if xstar.get(gid) != sid),
                      "n_differences_inside_varying_set": sum(1 for gid, sid in actual.items() if xstar.get(gid) != sid and gid in alts)},
           "n_solves": n_solves, "seconds": round(time.time() - t0, 1)}
    return res

if __name__ == "__main__":
    fp = OUT/"greenlight_real_data.json"; allres = json.load(open(fp, encoding="utf-8")) if fp.exists() else []
    for year in YEARS:
        for model in MODELS:
            r = analyse(year, model); old = [q for q in allres if q["year"] == year and q["model"] == model]
            if old and not r["actual"]["n_assigned"]: r["actual"] = old[0]["actual"]  # used assignments not distributed: keep the shipped counts
            allres = [q for q in allres if not (q["year"] == year and q["model"] == model)] + [r]
            json.dump(allres, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[{year} model {model}] groups={r['n_groups']} opt={[round(v,4) for v in r['optimal_stage_vector']]} ext={r['n_groups_at_external_in_opt']} "
                  f"varying={r['n_varying_groups']} ({r['share_varying']:.0%}) enumerated={r['n_optimal_assignments_enumerated']}{'+' if r['enumeration_capped'] else ''} "
                  f"actual_opt={r['actual']['is_optimal']} diff={r['actual']['n_groups_differing_from_x_star']} solves={r['n_solves']} t={r['seconds']}s", flush=True)
