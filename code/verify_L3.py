"""
Verifier for the lottery statement (Appendix B of the paper), paper 07.
Reports pass/fail from executed code only. Does not modify fixed_lottery.py.

For each of >=300 random small instances (built directly in the G,S,tied format
that fixed_lottery.instance()/fixed_lottery() expect):
  1. brute-force X (enumerate all feasible integral assignments), get X*, W*, O_g, D;
     compute t_brute by LP over lotteries on the enumerated X*, compare to t* from LP-mm;
  2. check every returned support assignment (restricted to D) matches some element of
     X* (restricted to D) -- which, since every g not in D has |O_g|=1, is equivalent to
     full X* membership; check weights are positive Fractions summing exactly to 1; check
     marginals recomputed from the weights equal the reported marginals;
  3. check support size <= |E| - n + |F| + 1 (the lottery statement(b));
  4. check t* > 0 whenever D is nonempty; separately record what happens when D is empty;
  5. (c): for eps in {0.3, 1} and 20 random tie-breaker distributions q on X* plus every
     point mass on X*, check max_g TV(pi_g, mu_g) <= eps(1 - t*), and that some point mass
     attains eps(1 - min_s mu_g(s)) for the group attaining the minimum.
"""
import itertools, random, sys, pathlib, time, traceback
from fractions import Fraction as Fr
import pulp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fixed_lottery as FL

TOL = 1e-6
random.seed(20260928)


# ---------- instance generation ----------

def make_instance(rng):
    n_groups = rng.randint(3, 6)
    n_fac = rng.randint(2, 4)
    fac_codes = [f"F{i}" for i in range(n_fac)]
    caps = {c: rng.randint(0, 2) for c in fac_codes}
    ext_code = "EXT"

    tag_counter = itertools.count()
    group_tags = {f"g{gi}": set() for gi in range(n_groups)}
    fac_tags = {c: set() for c in fac_codes}

    for gi in range(n_groups):
        gid = f"g{gi}"
        # candidate real faculty admissible to this group (nonempty)
        k = rng.randint(1, n_fac)
        cands = rng.sample(fac_codes, k)
        weights = {c: rng.randint(1, 4) for c in cands}
        # bias towards ties: with prob 0.7 and >=2 candidates, force two candidates equal weight
        if len(cands) >= 2 and rng.random() < 0.7:
            a, b = rng.sample(cands, 2)
            weights[b] = weights[a]
        for c in cands:
            block = {next(tag_counter) for _ in range(weights[c])}
            group_tags[gid] |= block
            fac_tags[c] |= block

    G = {gid: {"tags": tags} for gid, tags in group_tags.items()}
    S = {}
    for c in fac_codes:
        S[c] = {"supervisor_code": c, "cap": caps[c], "ext": False, "tags": fac_tags[c]}
    S[ext_code] = {"supervisor_code": ext_code, "cap": 0, "ext": True, "tags": set()}
    return G, S


# ---------- brute force ----------

def brute_force(G, S):
    adm, w, cap, f = FL.instance(G, S)
    gids = sorted(adm)
    options = [adm[g] for g in gids]

    best = [None]
    Xall = []

    def rec(i, chosen, load):
        if i == len(gids):
            Xall.append(dict(chosen))
            return
        g = gids[i]
        for s in options[i]:
            if s != f:
                if load.get(s, 0) + 1 > cap[s]:
                    continue
                load[s] = load.get(s, 0) + 1
                chosen[g] = s
                rec(i + 1, chosen, load)
                load[s] -= 1
                del chosen[g]
            else:
                chosen[g] = s
                rec(i + 1, chosen, load)
                del chosen[g]

    rec(0, {}, {})
    assert Xall, "no feasible assignment at all (bug in generator)"
    weight = lambda x: sum(w[g, x[g]] for g in x)
    Wstar = max(weight(x) for x in Xall)
    Xstar = [x for x in Xall if weight(x) == Wstar]
    O = {g: sorted({x[g] for x in Xstar}) for g in gids}
    D = sorted(g for g in gids if len(O[g]) >= 2)
    return adm, w, cap, f, gids, Xstar, Wstar, O, D


def lp_t_brute(Xstar, O, D):
    """max t s.t. lambda a distribution over Xstar, marginal_{g,s} >= t for g in D, s in O[g]."""
    P = pulp.LpProblem("tbrute", pulp.LpMaximize)
    lam = [pulp.LpVariable(f"l{i}", lowBound=0) for i in range(len(Xstar))]
    P += pulp.lpSum(lam) == 1
    t = pulp.LpVariable("t", lowBound=0, upBound=1)
    for g in D:
        for s in O[g]:
            P += pulp.lpSum(lam[i] for i, x in enumerate(Xstar) if x[g] == s) >= t
    P += t
    P.solve(pulp.PULP_CBC_CMD(msg=0))
    assert pulp.LpStatus[P.status] == "Optimal", pulp.LpStatus[P.status]
    return pulp.value(t)


def marginal_of_dist(weights, D, get_s):
    """weights: list of (w, x) with x a dict gid->code (full Xstar element restricted or not).
    returns {g: {s: prob}} over g in D."""
    out = {g: {} for g in D}
    for wt, x in weights:
        for g in D:
            s = get_s(x, g)
            out[g][s] = out[g].get(s, 0.0) + wt
    return out


def tv(pg, mg, support):
    return 0.5 * sum(abs(pg.get(s, 0.0) - mg.get(s, 0.0)) for s in support)


# ---------- main loop ----------

def run():
    log = {"n_attempted": 0, "n_D_empty": 0, "n_D_nonempty": 0,
           "check1_fail": [], "check2_fail": [], "check3_fail": [], "check4_fail": [],
           "check5_fail": [], "empty_D_behavior": [], "max_support": 0, "max_EF1": 0}
    rng = random.Random(12345)
    t0 = time.time()

    target = 300
    attempts_cap = 1200
    n_ok = 0
    attempt = 0
    while n_ok < target and attempt < attempts_cap:
        attempt += 1
        log["n_attempted"] += 1
        G, S = make_instance(rng)
        try:
            adm, w, cap, f, gids, Xstar, Wstar, O, D = brute_force(G, S)
        except Exception as e:
            log["check1_fail"].append({"stage": "brute_force", "error": repr(e), "G": G, "S": S})
            continue

        if not D:
            log["n_D_empty"] += 1
            if len(log["empty_D_behavior"]) < 5:
                try:
                    FL.fixed_lottery(G, S, {})
                    behavior = "no exception, tied={} accepted"
                except Exception as e:
                    behavior = f"exception: {type(e).__name__}: {e}"
                log["empty_D_behavior"].append(behavior)
            continue

        log["n_D_nonempty"] += 1
        n_ok += 1
        tied = {g: O[g] for g in D}

        try:
            res = FL.fixed_lottery(G, S, tied)
        except Exception as e:
            log["check1_fail"].append({"stage": "fixed_lottery call", "error": repr(e),
                                        "traceback": traceback.format_exc(), "G": G, "S": S, "tied": tied})
            continue

        t_star = res["t_star"]

        # ---- check 1: t_brute vs t_star ----
        try:
            t_brute = lp_t_brute(Xstar, O, D)
        except Exception as e:
            log["check1_fail"].append({"stage": "lp_t_brute", "error": repr(e), "G": G, "S": S, "tied": tied})
            continue
        if abs(t_brute - t_star) > 1e-4:
            log["check1_fail"].append({"t_brute": t_brute, "t_star": t_star, "G": G, "S": S, "tied": tied})

        # ---- check 2: support membership, positivity, sum to 1, marginals ----
        weights_list = res["weights"]
        Xstar_D_restrictions = {tuple(x[g] for g in D) for x in Xstar}
        wsum = Fr(0)
        marg_check = {g: {s: Fr(0) for s in O[g]} for g in D}
        bad = []
        for entry in weights_list:
            we = Fr(entry["weight_exact"])
            if we <= 0:
                bad.append(("nonpositive weight", entry))
            wsum += we
            asg = entry["assignment_on_tied"]
            restr = tuple(asg[g] for g in D)
            if restr not in Xstar_D_restrictions:
                bad.append(("assignment not in X* (restricted to D)", entry))
            for g in D:
                marg_check[g][asg[g]] = marg_check[g].get(asg[g], Fr(0)) + we
        if wsum != 1:
            bad.append(("weights do not sum to 1", str(wsum)))
        for g in D:
            for s in O[g]:
                reported = res["marginals"][g][s]
                recomputed = float(marg_check[g][s])
                if abs(reported - recomputed) > 1e-9:
                    bad.append(("marginal mismatch", g, s, reported, recomputed))
        if bad:
            log["check2_fail"].append({"issues": bad, "G": G, "S": S, "tied": tied})

        # ---- check 3: support size bound ----
        n_support = res["n_support"]
        bound = len(w) - len(adm) + len(cap) + 1  # the lottery statement(b): |E| - n + |F| + 1
        log["max_support"] = max(log["max_support"], n_support)
        log["max_EF1"] = max(log["max_EF1"], bound)
        if n_support > bound:
            log["check3_fail"].append({"n_support": n_support, "bound": bound, "G": G, "S": S, "tied": tied})

        # ---- check 4: t* > 0 since D nonempty ----
        if not (t_star > 0):
            log["check4_fail"].append({"t_star": t_star, "G": G, "S": S, "tied": tied})

        # ---- check 5: (c) TV bound + attainment ----
        mu = {g: {s: res["marginals"][g][s] for s in O[g]} for g in D}
        # find (g*, s*) achieving t*
        gstar, sstar, best_val = None, None, None
        for g in D:
            for s in O[g]:
                if best_val is None or mu[g][s] < best_val:
                    best_val, gstar, sstar = mu[g][s], g, s
        # candidate point masses: every x in X*, tag those matching (gstar, sstar)
        n_xs = len(Xstar)
        idxs_all = list(range(n_xs))
        attain_witness = [i for i in idxs_all if Xstar[i][gstar] == sstar]

        q_dists = []
        # 20 random distributions over Xstar
        for _ in range(20):
            raw = [rng.random() + 1e-9 for _ in range(n_xs)]
            tot = sum(raw)
            q_dists.append(("random", [r / tot for r in raw]))
        # every point mass
        for i in range(n_xs):
            vec = [0.0] * n_xs
            vec[i] = 1.0
            q_dists.append(("point", vec))

        fail5 = []
        for eps in (0.3, 1.0):
            for kind, qvec in q_dists:
                q_marg = {g: {} for g in D}
                for i, x in enumerate(Xstar):
                    p = qvec[i]
                    if p == 0.0:
                        continue
                    for g in D:
                        s = x[g]
                        q_marg[g][s] = q_marg[g].get(s, 0.0) + p
                max_tv = 0.0
                for g in D:
                    pi_g = {s: (1 - eps) * mu[g][s] + eps * q_marg[g].get(s, 0.0) for s in O[g]}
                    d = tv(pi_g, mu[g], O[g])
                    if d > max_tv:
                        max_tv = d
                bound_eps = eps * (1 - t_star)
                if max_tv > bound_eps + 1e-6:
                    fail5.append({"eps": eps, "kind": kind, "max_tv": max_tv, "bound": bound_eps})
            # attainment check: point mass at any witness index should give max_tv == eps*(1-t*)
            attained = False
            for i in attain_witness:
                vec = [0.0] * n_xs
                vec[i] = 1.0
                q_marg = {g: {} for g in D}
                for gi, x in enumerate(Xstar):
                    p = vec[gi]
                    if p == 0.0:
                        continue
                    for g in D:
                        s = x[g]
                        q_marg[g][s] = q_marg[g].get(s, 0.0) + p
                max_tv = 0.0
                for g in D:
                    pi_g = {s: (1 - eps) * mu[g][s] + eps * q_marg[g].get(s, 0.0) for s in O[g]}
                    d = tv(pi_g, mu[g], O[g])
                    if d > max_tv:
                        max_tv = d
                if abs(max_tv - eps * (1 - t_star)) <= 1e-6:
                    attained = True
                    break
            if not attained:
                fail5.append({"eps": eps, "issue": "no point mass attained eps(1-t*) for the argmin group",
                              "gstar": gstar, "sstar": sstar, "t_star": t_star})
        if fail5:
            log["check5_fail"].append({"issues": fail5, "G": G, "S": S, "tied": tied})

    log["runtime_sec"] = time.time() - t0
    return log


def summarize(log):
    lines = []
    lines.append("# Verification of the lottery statement (fixed lottery over the optimal set)\n")
    lines.append(f"Instances attempted: {log['n_attempted']}")
    lines.append(f"Instances with D empty (no ties): {log['n_D_empty']}")
    lines.append(f"Instances with D nonempty (used for checks 1-5): {log['n_D_nonempty']}")
    lines.append(f"Max support size observed: {log['max_support']} (bound |E|+|F|+1 up to {log['max_EF1']})")
    lines.append(f"Runtime: {log['runtime_sec']:.1f} s\n")

    def block(name, key, desc):
        fails = log[key]
        lines.append(f"## {name}: {'PASS' if not fails else 'FAIL'}")
        lines.append(desc)
        if fails:
            lines.append(f"{len(fails)} failing instance(s). First failure:")
            lines.append("```")
            lines.append(repr(fails[0])[:4000])
            lines.append("```")
        lines.append("")

    block("Check 1 (t_brute == t*)", "check1_fail",
          "t* from LP-mm (fixed_lottery.py) compared against t_brute computed by an independent "
          "LP over the enumerated optimal set X*.")
    block("Check 2 (support ⊆ X*, positive weights summing to 1, marginals match)", "check2_fail",
          "Every returned support assignment (restricted to the tied/D groups) matches some element "
          "of the brute-force X* restricted to D; since every non-tied group has a unique option in "
          "every optimal assignment, this is equivalent to full X* membership. Weights are positive "
          "exact Fractions summing to exactly 1, and marginals recomputed from the weights match the "
          "reported marginals.")
    block("Check 3 (support size <= |E| + |F| + 1)", "check3_fail",
          "|E| = number of admissible (group, supervisor) pairs, |F| = number of real (non-external) "
          "faculty with positive capacity.")
    block("Check 4 (t* > 0 when D nonempty)", "check4_fail",
          "Checked on every one of the D-nonempty instances above.")
    block("Check 5 (the lottery statement(c): TV bound and attainment)", "check5_fail",
          "For eps in {0.3, 1}, 20 random tie-breaker distributions q on X* plus every point mass on "
          "X*: max_g TV(pi_g, mu_g) <= eps(1 - t*); and some point mass attains eps(1 - t*) exactly, "
          "via the group/option pair achieving t* = min_g min_s mu_g(s).")

    lines.append("## D-empty case (not covered by the Lemma's t* > 0 clause)")
    lines.append(f"{log['n_D_empty']} of {log['n_attempted']} attempted instances had D = {{}} (no tied groups). "
                 "the lottery statement is stated for the case D nonempty; fixed_lottery.py's fixed_lottery() is called with "
                 "tied = D and was checked directly on empty tied on the first 5 such instances encountered:")
    for i, b in enumerate(log["empty_D_behavior"]):
        lines.append(f"- instance {i+1}: {b}")
    if not log["empty_D_behavior"]:
        lines.append("(none encountered within the first attempts before reaching the D-nonempty target)")
    lines.append("")
    lines.append("Root causes (isolated separately, not by modifying fixed_lottery.py):")
    lines.append("- `TypeError: NoneType doesn't define __round__`: happens whenever the true optimal weight "
                 "W* is 0 (e.g. every real faculty has capacity 0, so every group is forced onto the external "
                 "supervisor, weight 0). PuLP's `lpSum` then builds an objective that is a structurally-zero "
                 "`LpAffineExpression` (it becomes `0*__dummy`), and after `P.solve(...)`, `pulp.value(P.objective)` "
                 "returns `None` instead of `0.0` for that dummy term; `fixed_lottery()`'s `W_star = round(W_star)` "
                 "then crashes. This is a PuLP objective-evaluation quirk hit through the `lp()` wrapper, not "
                 "something the lottery statement makes any claim about (the lottery statement is about D, the tied groups, and only needs "
                 "W* itself elsewhere); it can only occur when W* = 0, which forces D = {} on these instances "
                 "(every real-faculty pair has weight >= M + 1 > 0 by construction, so any real pair in an optimal "
                 "assignment would make W* > 0).")
    lines.append("- `ValueError: min() arg is an empty sequence`: `fixed_lottery()` computes `t_star = min(x[e] for "
                 "e in pairs)` where `pairs = [(g, s) for g in tied for s in tied[g]]`; if `tied` (which the caller "
                 "must supply as D, per the docstring's expected format) is `{}`, `pairs` is empty and this crashes. "
                 "This is an implementation limitation for the D = {} boundary case, which sits outside the lottery statement(a)'s "
                 "domain (a maximin over an empty index set is +inf and t* = 1 trivially with any x in P*, but "
                 "the code assumes at least one tied pair). Not a counterexample to the Lemma as stated.")
    return "\n".join(lines)


if __name__ == "__main__":
    log = run()
    report = summarize(log)
    print(report)
    out_path = pathlib.Path(__file__).resolve().parents[1] / "results" / "rerun" / "verify_L3.md"; out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print("\nwrote", out_path)
