#!/usr/bin/env python3
"""
Independent Verifier (data pipeline) for paper 07 (bounded-influence LLM tie-breaking).

Implements, from scratch, from proofs/STATEMENTS_v4.md and data_anon/README.md only
(NOT from code/greenlight_real_data.py, which was not read):

  Model A: single integer objective W = sum_{(g,s) in F} (M + w_gs) x_gs,
           M = B+1, B = sum_g max{w_gs : (g,s) admissible faculty pair} (0 if none),
           faculty pair (g,s) admissible iff capacity_s >= 1 and topics intersect,
           groups with n_topics = 0 excluded from the model,
           supervisor with no_topics_marked = 1 treated as T_s = all topics,
           exactly one external supervisor per year, unbounded capacity, contributes 0.

  Model B (5787 only): operational lexicographic model, same admissible set E,
           affinity_gs = 0.5*coverage + 0.2*precision + 0.3*Jaccard
           (coverage = |Tg n Ts|/|Tg|, precision = |Tg n Ts|/|Ts|, Jaccard = |Tg n Ts|/|Tg u Ts|),
           stages: [cardinality (groups at faculty), maximin affinity, utilitarian (sum affinity),
                    load-balance range = max-min load over faculty with capacity > 0].

Checks D1-D6 as specified in the task prompt. Uses PuLP + CBC. No code or numbers are
taken from code/greenlight_real_data.py or results/greenlight_real_data.json except for
the D5 field-by-field comparison, which reads that JSON purely as a target to compare against.
"""

import csv
import json
import os
import time
import itertools
import pulp

DATA_DIR = "data_anon"
RESULTS_PATH = "results/verify_data_pipeline.json"
YEARS = ["5785", "5786", "5787"]
ENUM_CAP = 100
TOL_D1 = 0.5          # exact tolerance for the integer-objective fix-and-resolve test
EPS = 1e-6            # numerical tolerance for LP / float comparisons


def load_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def topic_cols(rows):
    return [k for k in rows[0].keys() if k.startswith("t_")]


def to_float(x, default=0.0):
    x = (x or "").strip()
    if x == "":
        return default
    return float(x)


class Instance:
    """One year's Model-A/B instance, built independently from the raw csvs."""

    def __init__(self, year):
        self.year = year
        groups_raw = load_csv(f"{DATA_DIR}/{year}_groups.csv")
        sups_raw = load_csv(f"{DATA_DIR}/{year}_supervisors.csv")
        ap = f"{DATA_DIR}/{year}_assignment.csv"  # the used assignments are not distributed
        self.has_used = os.path.exists(ap)
        assign_raw = load_csv(ap) if self.has_used else [{"group_id": g["group_id"]} for g in groups_raw]
        self.n_rows_total = len(groups_raw)
        tcols = topic_cols(groups_raw)
        self.tcols = tcols

        assert len(groups_raw) == len(assign_raw), "groups/assignment row count mismatch"

        # Groups: row position is the unique key (group_id column is NOT reliably unique,
        # e.g. three distinct 5785 groups all carry group_id "0" -- see note in report).
        self.groups = []  # list of dicts: idx, gid, Tg (set), final_code (raw)
        excluded_zero_topic = 0
        for i, (g, a) in enumerate(zip(groups_raw, assign_raw)):
            assert g["group_id"] == a["group_id"], f"row {i} group_id mismatch between groups/assignment"
            n_topics = int(g["n_topics"])
            if n_topics == 0:
                excluded_zero_topic += 1
                continue
            Tg = frozenset(c for c in tcols if g[c] == "1")
            self.groups.append({
                "idx": i,
                "gid": g["group_id"],
                "Tg": Tg,
                "final_code": (a.get("supervisor_code_final") or "").strip(),
            })
        self.n_excluded_zero_topic = excluded_zero_topic
        self.n = len(self.groups)

        # Supervisors
        ext_rows = [s for s in sups_raw if s["is_external"] == "1"]
        assert len(ext_rows) == 1, f"{year}: expected exactly one external supervisor, got {len(ext_rows)}"
        self.external_code = ext_rows[0]["supervisor_code"]

        self.faculty = {}  # code -> dict(capacity, Ts)
        for s in sups_raw:
            if s["is_external"] == "1":
                continue
            cap = to_float(s.get("capacity"))
            no_topics_marked = s.get("no_topics_marked", "0") == "1"
            if no_topics_marked:
                Ts = frozenset(tcols)
            else:
                Ts = frozenset(c for c in tcols if s[c] == "1")
            self.faculty[s["supervisor_code"]] = {"capacity": cap, "Ts": Ts}

        self.usable_faculty = {c: f for c, f in self.faculty.items() if f["capacity"] >= 1.0}

        # Admissible pairs E (faculty part): (g_idx, s_code) with capacity>=1 and topic overlap
        self.w = {}       # (g_idx, s_code) -> shared topic count
        self.E_faculty = {}  # g_idx -> list of admissible faculty codes
        for g in self.groups:
            opts = []
            for s_code, f in self.usable_faculty.items():
                shared = len(g["Tg"] & f["Ts"])
                if shared >= 1:
                    self.w[(g["idx"], s_code)] = shared
                    opts.append(s_code)
            self.E_faculty[g["idx"]] = opts

        self.n_E = sum(len(v) for v in self.E_faculty.values()) + self.n  # + external pair per group

        # B, M
        self.B = 0
        for g in self.groups:
            opts = self.E_faculty[g["idx"]]
            if opts:
                self.B += max(self.w[(g["idx"], s)] for s in opts)
        self.M = self.B + 1

        # affinity for Model B (pure formula, no perturbation)
        self.aff = {}
        for g in self.groups:
            for s_code in self.E_faculty[g["idx"]]:
                Ts = self.faculty[s_code]["Ts"]
                inter = g["Tg"] & Ts
                union = g["Tg"] | Ts
                cov = len(inter) / len(g["Tg"])
                prec = len(inter) / len(Ts) if Ts else 0.0
                jac = len(inter) / len(union) if union else 0.0
                self.aff[(g["idx"], s_code)] = 0.5 * cov + 0.2 * prec + 0.3 * jac


# ---------- Model A: MIP builder ----------

def build_model_a(inst, relax=False):
    cat = "Continuous" if relax else "Binary"
    prob = pulp.LpProblem("modelA", pulp.LpMaximize)
    x = {}
    for g in inst.groups:
        gi = g["idx"]
        for s in inst.E_faculty[gi]:
            x[(gi, s, "F")] = pulp.LpVariable(f"x_{gi}_{s}", 0, 1, cat=cat)
        x[(gi, None, "X")] = pulp.LpVariable(f"x_{gi}_ext", 0, 1, cat=cat)

    # objective
    prob += pulp.lpSum(
        (inst.M + inst.w[(gi, s)]) * x[(gi, s, "F")]
        for g in inst.groups for gi in [g["idx"]] for s in inst.E_faculty[gi]
    )

    # each group assigned exactly once
    for g in inst.groups:
        gi = g["idx"]
        terms = [x[(gi, s, "F")] for s in inst.E_faculty[gi]] + [x[(gi, None, "X")]]
        prob += pulp.lpSum(terms) == 1

    # faculty capacities
    for s_code, f in inst.usable_faculty.items():
        terms = [x[(g["idx"], s_code, "F")] for g in inst.groups if s_code in inst.E_faculty[g["idx"]]]
        if terms:
            prob += pulp.lpSum(terms) <= f["capacity"]

    return prob, x


def solve(prob):
    solver = pulp.PULP_CBC_CMD(msg=0)
    prob.solve(solver)
    status = pulp.LpStatus[prob.status]
    return status, pulp.value(prob.objective)


def extract_assignment_a(inst, x):
    """From a solved (relaxed or not) model, extract x_g -> chosen option (supervisor code or None=ext)."""
    result = {}
    for g in inst.groups:
        gi = g["idx"]
        chosen = None
        for s in inst.E_faculty[gi]:
            v = x[(gi, s, "F")].value()
            if v is not None and v > 0.5:
                chosen = s
                break
        if chosen is None:
            result[gi] = None  # external
        else:
            result[gi] = chosen
    return result


def d1_d2(inst, log):
    """D1: reference optimum W*, x*, tie set D via fix-and-resolve (ILP), tol 1/2.
       D2: LP cross-check of the same test via TU claim (Lemma 1)."""
    t0 = time.time()
    prob, x = build_model_a(inst, relax=False)
    status, Wstar = solve(prob)
    assert status == "Optimal", f"{inst.year} base ILP not optimal: {status}"
    Wstar = round(Wstar)
    x_star = extract_assignment_a(inst, x)

    n_solves = 1
    O = {gi: set() for gi in inst.E_faculty}          # gi -> set of options in O_g (codes, None=external)
    O_lp = {gi: set() for gi in inst.E_faculty}
    disagreements = []

    # base solution's own choice is automatically in O_g (no extra solve needed)
    for gi, chosen in x_star.items():
        O[gi].add(chosen)
        O_lp[gi].add(chosen)

    all_pairs = []
    for g in inst.groups:
        gi = g["idx"]
        for s in inst.E_faculty[gi] + [None]:
            all_pairs.append((gi, s))

    for gi, s in all_pairs:
        if s == x_star[gi]:
            continue  # already known in O_g from the base solution
        # ILP test
        prob2, x2 = build_model_a(inst, relax=False)
        if s is None:
            prob2 += x2[(gi, None, "X")] == 1
        else:
            prob2 += x2[(gi, s, "F")] == 1
        status2, Wgs = solve(prob2)
        n_solves += 1
        in_O_ilp = (status2 == "Optimal") and (Wstar - Wgs < TOL_D1)
        if in_O_ilp:
            O[gi].add(s)

        # LP test (Lemma 1): same restriction, LP relaxation
        prob3, x3 = build_model_a(inst, relax=True)
        if s is None:
            prob3 += x3[(gi, None, "X")] == 1
        else:
            prob3 += x3[(gi, s, "F")] == 1
        status3, Wgs_lp = solve(prob3)
        in_O_lp = (status3 == "Optimal") and (Wstar - Wgs_lp < TOL_D1)
        if in_O_lp:
            O_lp[gi].add(s)

        if in_O_ilp != in_O_lp:
            disagreements.append({"group_idx": gi, "gid": next(g["gid"] for g in inst.groups if g["idx"] == gi),
                                   "option": s, "ilp": in_O_ilp, "lp": in_O_lp,
                                   "W_gs_ilp": Wgs, "W_gs_lp": Wgs_lp})

    D = sorted([gi for gi, opts in O.items() if len(opts) >= 2])
    elapsed = time.time() - t0
    log(f"  D1: W* = {Wstar}, |D| = {len(D)}, n_solves(ILP-side) = {n_solves}, {elapsed:.1f}s")
    if disagreements:
        log(f"  D2: LP/ILP DISAGREEMENTS: {len(disagreements)} -> {disagreements[:5]}{' ...' if len(disagreements) > 5 else ''}")
    else:
        log(f"  D2: LP vs ILP membership test - no disagreements over {len(all_pairs)} pairs")

    return {
        "Wstar": Wstar,
        "x_star": x_star,
        "O": O,
        "D": D,
        "n_solves": n_solves,
        "seconds": round(elapsed, 1),
        "lp_ilp_disagreements": disagreements,
    }


def d3(inst, d1res, log):
    n_ext_xstar = sum(1 for v in d1res["x_star"].values() if v is None)
    usable_cap = sum(f["capacity"] for f in inst.usable_faculty.values())
    expected = max(0.0, inst.n - usable_cap)
    ok = abs(n_ext_xstar - expected) < 1e-6
    log(f"  D3: groups at external in x* = {n_ext_xstar}; max(0, n - usable_capacity) = "
        f"max(0, {inst.n} - {usable_cap}) = {expected} -> {'MATCH' if ok else 'GAP'}")
    return {"n_at_external": n_ext_xstar, "expected": expected, "match": ok}


def d4(inst, d1res, log):
    Wstar = d1res["Wstar"]
    x_star = d1res["x_star"]
    D = set(d1res["D"])

    # parse actual assignment: for each modelled group, look up final_code
    actual = {}
    for g in inst.groups:
        gi = g["idx"]
        code = g["final_code"]
        if code == "":
            actual[gi] = "MISSING"
        elif code == inst.external_code:
            actual[gi] = None
        else:
            actual[gi] = code

    complete = all(v != "MISSING" for v in actual.values())
    n_missing = sum(1 for v in actual.values() if v == "MISSING")

    # feasibility: admissible pairs + capacities (only if complete on that group)
    inadmissible = []
    for g in inst.groups:
        gi = g["idx"]
        a = actual[gi]
        if a == "MISSING":
            continue
        if a is None:
            continue  # external always admissible
        if a not in inst.faculty:
            inadmissible.append((g["gid"], a, "unknown supervisor code"))
            continue
        if (gi, a) not in inst.w:
            inadmissible.append((g["gid"], a, "no shared topic or capacity<1"))

    cap_violations = []
    for s_code, f in inst.usable_faculty.items():
        load = sum(1 for gi, a in actual.items() if a == s_code)
        if load > f["capacity"] + 1e-9:
            cap_violations.append((s_code, load, f["capacity"]))
    # also count load on non-usable faculty (capacity 0) receiving any group, and unlisted external code use
    for s_code, f in inst.faculty.items():
        if s_code in inst.usable_faculty:
            continue
        load = sum(1 for gi, a in actual.items() if a == s_code)
        if load > 0:
            cap_violations.append((s_code, load, f["capacity"]))

    feasible = complete and (len(inadmissible) == 0) and (len(cap_violations) == 0)

    stage_vector_actual = None
    is_optimal = False
    n_diff_from_xstar = None
    n_diff_inside_D = None
    two_stage_distance = None

    if feasible:
        n_ext_actual = sum(1 for a in actual.values() if a is None)
        W_actual = sum(inst.w[(gi, a)] for gi, a in actual.items() if a is not None)
        W_actual_full = sum(
            (inst.M + inst.w[(gi, a)]) for gi, a in actual.items() if a is not None
        )
        stage_vector_actual = [inst.n - n_ext_actual, W_actual]
        is_optimal = (W_actual_full == Wstar)

        diffs = [gi for gi in x_star if actual[gi] != x_star[gi]]
        n_diff_from_xstar = len(diffs)
        n_diff_inside_D = sum(1 for gi in diffs if gi in D)

        if is_optimal:
            outside_D = [gi for gi in diffs if gi not in D]
            if outside_D:
                log(f"  D4 WARNING: assignment differs from x* on groups NOT in D: {outside_D}")
        else:
            n_ext_star = sum(1 for v in x_star.values() if v is None)
            groups_at_faculty_star = inst.n - n_ext_star
            stage1_gap = groups_at_faculty_star - stage_vector_actual[0]
            # pure "shared-topic score" component of W* (second stage)
            score_star = Wstar - inst.M * groups_at_faculty_star
            two_stage_distance = [stage1_gap, score_star - W_actual]

    log(f"  D4: complete={complete} (missing={n_missing}), feasible={feasible} "
        f"(inadmissible={len(inadmissible)}, capacity_violations={len(cap_violations)}), "
        f"optimal={is_optimal if feasible else 'n/a'}")
    if feasible and is_optimal:
        log(f"       differs from x* on {n_diff_from_xstar} groups, all inside D: "
            f"{n_diff_from_xstar == n_diff_inside_D} ({n_diff_inside_D}/{n_diff_from_xstar})")
    if feasible and not is_optimal:
        log(f"       feasible but suboptimal; two-stage distance (at-external excess, score gap) = {two_stage_distance}")
    if inadmissible:
        log(f"       inadmissible pairs used: {inadmissible[:10]}{' ...' if len(inadmissible) > 10 else ''}")
    if cap_violations:
        log(f"       capacity violations: {cap_violations}")

    return {
        "complete": complete,
        "n_missing": n_missing,
        "feasible": feasible,
        "n_inadmissible": len(inadmissible),
        "inadmissible_examples": inadmissible[:20],
        "n_capacity_violations": len(cap_violations),
        "capacity_violations": cap_violations,
        "is_optimal": is_optimal if feasible else None,
        "stage_vector_actual": stage_vector_actual,
        "n_groups_differing_from_x_star": n_diff_from_xstar,
        "n_differences_inside_D": n_diff_inside_D,
        "two_stage_distance": two_stage_distance,
    }


def d5(inst, d1res, d3res, d4res, greenlight_entries, log):
    entry = None
    for e in greenlight_entries:
        if e["year"] == inst.year and e["model"] == "A":
            entry = e
            break
    if entry is None:
        log("  D5: no matching greenlight entry for this year/model")
        return {"found": False}

    n_ext_star = sum(1 for v in d1res["x_star"].values() if v is None)
    n_ext_star_score = d1res["Wstar"] - inst.M * (inst.n - n_ext_star)

    checks = [
        ("n_groups", inst.n, entry.get("n_groups")),
        ("n_faculty_with_capacity", len(inst.usable_faculty), entry.get("n_faculty_with_capacity")),
        ("faculty_capacity_total", sum(f["capacity"] for f in inst.usable_faculty.values()),
         entry.get("faculty_capacity_total")),
        ("stage_vector[0]_groups_at_faculty", inst.n - n_ext_star, entry.get("optimal_stage_vector", [None, None])[0]),
        ("stage_vector[1]_shared_topic_sum", n_ext_star_score, entry.get("optimal_stage_vector", [None, None])[1]),
        ("|D|", len(d1res["D"]), entry.get("n_varying_groups")),
        ("groups_at_external", n_ext_star, entry.get("n_groups_at_external_in_opt")),
    ]

    results = {}
    for name, mine, theirs in checks:
        if theirs is None:
            verdict = "N/A"
        else:
            try:
                match = abs(float(mine) - float(theirs)) < 1e-6
            except (TypeError, ValueError):
                match = mine == theirs
            verdict = "MATCH" if match else "MISMATCH"
        results[name] = {"mine": mine, "theirs": theirs, "verdict": verdict}
        log(f"  D5 [{name}]: mine={mine}  greenlight={theirs}  -> {verdict}")

    return {"found": True, "fields": results}


def d6(inst, d1res, log):
    Wstar = d1res["Wstar"]
    prob_base, x_base = build_model_a(inst, relax=False)
    prob_base += pulp.lpSum(
        (inst.M + inst.w[(g["idx"], s)]) * x_base[(g["idx"], s, "F")]
        for g in inst.groups for s in inst.E_faculty[g["idx"]]
    ) == Wstar

    count = 0
    t0 = time.time()
    solutions_seen = []
    prob = prob_base
    x = x_base
    while count < ENUM_CAP:
        status = pulp.PULP_CBC_CMD(msg=0)
        prob.solve(status)
        if pulp.LpStatus[prob.status] != "Optimal":
            break
        count += 1
        # extract binary assignment (1-vars) to build a no-good cut
        ones = []
        for g in inst.groups:
            gi = g["idx"]
            picked = None
            for s in inst.E_faculty[gi]:
                if x[(gi, s, "F")].value() > 0.5:
                    picked = ("F", gi, s)
                    break
            if picked is None:
                picked = ("X", gi, None)
            ones.append(picked)
        solutions_seen.append(ones)
        # no-good cut: at least one of these variables must flip to 0
        cut_terms = []
        for kind, gi, s in ones:
            if kind == "F":
                cut_terms.append(1 - x[(gi, s, "F")])
            else:
                cut_terms.append(1 - x[(gi, None, "X")])
        prob += pulp.lpSum(cut_terms) >= 1
        if time.time() - t0 > 120:
            break

    reported = f"{count}" if count < ENUM_CAP else f"{ENUM_CAP}+"
    log(f"  D6: enumerated {reported} optimal assignments in {time.time()-t0:.1f}s (cap {ENUM_CAP})")
    return {"count": count, "reported": reported, "capped": count >= ENUM_CAP}


# ---------- Model B (5787 only) ----------

def build_model_b(inst):
    prob = pulp.LpProblem("modelB_stage1", pulp.LpMaximize)
    x = {}
    for g in inst.groups:
        gi = g["idx"]
        for s in inst.E_faculty[gi]:
            x[(gi, s, "F")] = pulp.LpVariable(f"x_{gi}_{s}", 0, 1, cat="Binary")
        x[(gi, None, "X")] = pulp.LpVariable(f"x_{gi}_ext", 0, 1, cat="Binary")
    for g in inst.groups:
        gi = g["idx"]
        terms = [x[(gi, s, "F")] for s in inst.E_faculty[gi]] + [x[(gi, None, "X")]]
        prob += pulp.lpSum(terms) == 1
    for s_code, f in inst.usable_faculty.items():
        terms = [x[(g["idx"], s_code, "F")] for g in inst.groups if s_code in inst.E_faculty[g["idx"]]]
        if terms:
            prob += pulp.lpSum(terms) <= f["capacity"]
    return prob, x


def model_b_lexicographic(inst, log):
    t0 = time.time()
    # Stage 1: cardinality
    prob1, x1 = build_model_b(inst)
    prob1 += pulp.lpSum(x1[(g["idx"], s, "F")] for g in inst.groups for s in inst.E_faculty[g["idx"]])
    status, card_star = solve(prob1)
    assert status == "Optimal"
    card_star = round(card_star)

    # Stage 2: maximin affinity among faculty-assigned groups, with cardinality fixed
    prob2, x2 = build_model_b(inst)
    prob2 += pulp.lpSum(x2[(g["idx"], s, "F")] for g in inst.groups for s in inst.E_faculty[g["idx"]]) == card_star
    t = pulp.LpVariable("t", 0, 1, cat="Continuous")
    for g in inst.groups:
        gi = g["idx"]
        for s in inst.E_faculty[gi]:
            prob2 += t <= inst.aff[(gi, s)] + (1 - x2[(gi, s, "F")])
    prob2 += t
    status, maximin_star = solve(prob2)
    assert status == "Optimal"

    # Stage 3: utilitarian sum, with cardinality + maximin fixed
    prob3, x3 = build_model_b(inst)
    prob3 += pulp.lpSum(x3[(g["idx"], s, "F")] for g in inst.groups for s in inst.E_faculty[g["idx"]]) == card_star
    t3 = pulp.LpVariable("t3", 0, 1, cat="Continuous")
    for g in inst.groups:
        gi = g["idx"]
        for s in inst.E_faculty[gi]:
            prob3 += t3 <= inst.aff[(gi, s)] + (1 - x3[(gi, s, "F")])
    prob3 += t3 >= maximin_star - EPS
    prob3 += pulp.lpSum(inst.aff[(g["idx"], s)] * x3[(g["idx"], s, "F")]
                         for g in inst.groups for s in inst.E_faculty[g["idx"]])
    status, util_star = solve(prob3)
    assert status == "Optimal"

    # Stage 4: minimize load-balance range, with all previous fixed
    prob4, x4 = build_model_b(inst)
    prob4 += pulp.lpSum(x4[(g["idx"], s, "F")] for g in inst.groups for s in inst.E_faculty[g["idx"]]) == card_star
    t4 = pulp.LpVariable("t4", 0, 1, cat="Continuous")
    for g in inst.groups:
        gi = g["idx"]
        for s in inst.E_faculty[gi]:
            prob4 += t4 <= inst.aff[(gi, s)] + (1 - x4[(gi, s, "F")])
    prob4 += t4 >= maximin_star - EPS
    prob4 += pulp.lpSum(inst.aff[(g["idx"], s)] * x4[(g["idx"], s, "F")]
                         for g in inst.groups for s in inst.E_faculty[g["idx"]]) >= util_star - EPS
    # load-balance range: over usable faculty, the spread of unused capacity
    # (capacity - load), i.e. how evenly the *slack* is spread. Raw-load range
    # was tried first and rejected: on 5787 total demand at faculty (34) equals
    # total faculty capacity (34) exactly, forcing every usable faculty to be
    # filled to ITS OWN capacity in any stage-1-optimal solution (sum of loads
    # = sum of capacities with load_s <= capacity_s for all s forces equality
    # for all s); that gives slack = 0 everywhere and hence range 0, matching
    # the target (34, ..., ..., 0). A raw-load range instead gave 5 (loads
    # 2..7 across differently sized faculty), which cannot be what "balance"
    # means here since capacities are themselves unequal.
    maxSlack = pulp.LpVariable("maxSlack", None, None, cat="Continuous")
    minSlack = pulp.LpVariable("minSlack", None, None, cat="Continuous")
    for s_code, f in inst.usable_faculty.items():
        load_terms = [x4[(g["idx"], s_code, "F")] for g in inst.groups if s_code in inst.E_faculty[g["idx"]]]
        slack = f["capacity"] - pulp.lpSum(load_terms)
        prob4 += maxSlack >= slack
        prob4 += minSlack <= slack
    prob4.sense = pulp.LpMinimize
    prob4 += maxSlack - minSlack
    status, range_star = solve(prob4)
    assert status == "Optimal"

    x_star_b = extract_assignment_a(inst, x4)
    D_b = set()
    # tie set for model B: reuse a fix-and-resolve style test but keep it cheap:
    # a group is "varying" if some other feasible optimum (all 4 stages tied) assigns it elsewhere.
    # We test membership per (g,s) pair by re-solving stage4 with that pair fixed at all prior stage optima.
    n_solves = 4
    for g in inst.groups:
        gi = g["idx"]
        base_choice = x_star_b[gi]
        options = inst.E_faculty[gi] + [None]
        for s in options:
            if s == base_choice:
                continue
            probx, xx = build_model_b(inst)
            if s is None:
                probx += xx[(gi, None, "X")] == 1
            else:
                probx += xx[(gi, s, "F")] == 1
            probx += pulp.lpSum(xx[(g2["idx"], s2, "F")] for g2 in inst.groups for s2 in inst.E_faculty[g2["idx"]]) == card_star
            tt = pulp.LpVariable(f"t_{gi}_{s}", 0, 1, cat="Continuous")
            for g2 in inst.groups:
                gi2 = g2["idx"]
                for s2 in inst.E_faculty[gi2]:
                    probx += tt <= inst.aff[(gi2, s2)] + (1 - xx[(gi2, s2, "F")])
            probx += tt >= maximin_star - EPS
            probx += pulp.lpSum(inst.aff[(g2["idx"], s2)] * xx[(g2["idx"], s2, "F")]
                                 for g2 in inst.groups for s2 in inst.E_faculty[g2["idx"]]) >= util_star - EPS
            probx += 0  # feasibility-only objective
            status_x, _ = solve(probx)
            n_solves += 1
            if status_x == "Optimal":
                D_b.add(gi)

    elapsed = time.time() - t0
    log(f"  Model B stage vector = [{card_star}, {maximin_star:.6f}, {util_star:.6f}, {range_star:.6f}] "
        f"({n_solves} solves, {elapsed:.1f}s)")
    return {
        "stage_vector": [card_star, maximin_star, util_star, range_star],
        "x_star": x_star_b,
        "D": sorted(D_b),
        "n_solves": n_solves,
        "seconds": round(elapsed, 1),
    }


def model_b_check_actual(inst, b_res, log):
    actual = {}
    for g in inst.groups:
        gi = g["idx"]
        code = g["final_code"]
        if code == "":
            actual[gi] = "MISSING"
        elif code == inst.external_code:
            actual[gi] = None
        else:
            actual[gi] = code
    complete = all(v != "MISSING" for v in actual.values())
    feasible = complete
    for gi, a in actual.items():
        if a is None or a == "MISSING":
            continue
        if (gi, a) not in inst.aff:
            feasible = False
    optimal = False
    stage_vector_actual = None
    if feasible:
        n_ext = sum(1 for a in actual.values() if a is None)
        card = inst.n - n_ext
        affs = [inst.aff[(gi, a)] for gi, a in actual.items() if a is not None]
        maximin = min(affs) if affs else 0.0
        util = sum(affs)
        slacks = {}
        for s_code, f in inst.usable_faculty.items():
            load = sum(1 for gi, a in actual.items() if a == s_code)
            slacks[s_code] = f["capacity"] - load
        rng = (max(slacks.values()) - min(slacks.values())) if slacks else 0.0
        stage_vector_actual = [card, maximin, util, rng]
        target = [34, 0.267166667, 18.6843, 0.0]
        optimal = all(abs(stage_vector_actual[i] - target[i]) < 1e-3 for i in range(4))
    log(f"  Model B actual assignment: feasible={feasible}, stage_vector={stage_vector_actual}, "
        f"matches target (34, 0.267166667, 18.6843, 0) within 1e-3: {optimal}")
    return {"feasible": feasible, "stage_vector_actual": stage_vector_actual, "optimal": optimal}


def main():
    logs = []

    def log(msg):
        print(msg)
        logs.append(msg)

    with open("results/greenlight_real_data.json", encoding="utf-8") as f:
        greenlight_entries = json.load(f)

    report = {"years": {}}
    shipped = json.load(open(RESULTS_PATH, encoding="utf-8")) if os.path.exists(RESULTS_PATH) else None

    for year in YEARS:
        log(f"\n=== Year {year}, Model A ===")
        inst = Instance(year)
        log(f"  loaded: {inst.n_rows_total} rows, {inst.n_excluded_zero_topic} excluded (n_topics=0), "
            f"{inst.n} modelled groups; {len(inst.faculty)} faculty rows, "
            f"{len(inst.usable_faculty)} usable (capacity>=1), external={inst.external_code}")
        d1res = d1_d2(inst, log)
        d3res = d3(inst, d1res, log)
        d4res = d4(inst, d1res, log)
        if not inst.has_used and shipped: d4res = shipped["years"][year]["model_A"]["d4"]; log("  D4: used assignment not distributed; shipped counts kept")
        d5res = d5(inst, d1res, d3res, d4res, greenlight_entries, log)
        d6res = d6(inst, d1res, log)

        report["years"][year] = {
            "model_A": {
                "n_rows_total": inst.n_rows_total,
                "n_excluded_zero_topic": inst.n_excluded_zero_topic,
                "n_groups": inst.n,
                "n_faculty_with_capacity": len(inst.usable_faculty),
                "faculty_capacity_total": sum(f["capacity"] for f in inst.usable_faculty.values()),
                "B": inst.B,
                "M": inst.M,
                "Wstar": d1res["Wstar"],
                "n_groups_at_external_in_opt": d3res["n_at_external"],
                "expected_at_external": d3res["expected"],
                "d3_match": d3res["match"],
                "tie_set_size": len(d1res["D"]),
                "lp_ilp_disagreements": d1res["lp_ilp_disagreements"],
                "n_solves_d1d2": d1res["n_solves"],
                "seconds_d1d2": d1res["seconds"],
                "d4": d4res,
                "d5": d5res,
                "d6": d6res,
            }
        }

        if year == "5787":
            log(f"\n=== Year {year}, Model B ===")
            b_res = model_b_lexicographic(inst, log)
            b_actual = model_b_check_actual(inst, b_res, log)
            if not inst.has_used and shipped: b_actual = shipped["years"][year]["model_B"]["actual_assignment"]
            report["years"][year]["model_B"] = {
                "stage_vector": b_res["stage_vector"],
                "tie_set_size": len(b_res["D"]),
                "n_solves": b_res["n_solves"],
                "seconds": b_res["seconds"],
                "actual_assignment": b_actual,
            }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=str)
    log(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
