#!/usr/bin/env python3
"""
Executed verifier for STATEMENT_L2_v1.md (Lemma 2: tie set from one optimum,
via min-cost-flow residual network / SCC characterisation).

Verifier role: report PASS/FAIL ONLY from executed code (brute force +
scipy.optimize.linprog with HiGHS + a hand-rolled Tarjan SCC), never from
reasoning about the math. No networkx is used (per instructions), and no
external LP/flow solver beyond scipy is used.

Model (same instance generator as verify_statements.py):
  - Groups G (n), faculty supervisors F (k) with capacities c_s in Z_{>=0},
    one external supervisor f with unbounded (effectively capacity n) slots.
  - Topic set T. T_g nonempty subset of T for each group; T_s subset of T
    for each faculty supervisor s (T_s = T if the supervisor marked nothing).
  - Admissible pairs: (g,s) for s in F with c_s>=1 and T_g cap T_s != {},
    plus (g,f) for every g (external always admissible).
  - w_gs = |T_g cap T_s|, M = 1 + max_g max_s w_gs, p_gs = M + w_gs for
    s in F, p_gf = 0. W(x) = sum p_gs x_gs. X* = argmax W over assignments.
  - O_g = {s : exists x in X* with x_gs = 1}, D = {g : |O_g| >= 2}.

Flow network N (as in STATEMENT_L2_v1.md):
  nodes {a}(source), G, F, {f}(external), {z}(sink)
  a -> g            cap 1        cost 0
  g -> s (s in F)   cap 1        cost -p_gs      (only if (g,s) admissible)
  g -> f            cap 1        cost 0          (external always admissible)
  s -> z (s in F)   cap c_s      cost 0
  f -> z            cap n        cost 0

Integral value-n flows <-> assignments x in X, flow cost = -W(x), so
minimum-cost flows of value n <-> X*.
"""

import itertools
import sys

import numpy as np
from scipy.optimize import linprog

SEED = 20260928
rng = np.random.default_rng(SEED)

N_RANDOM = 400
TOL = 1e-9          # brute-force equality tolerance
RC_TOL = 1e-6        # reduced-cost "zero" tolerance
LP_TOL = 1e-6        # LP objective / integrality tolerance
INT_TOL = 1e-6


# ---------------------------------------------------------------------------
# Instance: random generator (same distributions as verify_statements.py)
# or explicit construction (for edge cases)
# ---------------------------------------------------------------------------
class Instance:
    def __init__(self, rng=None, n=None, k=None, m=None, Tg=None, Ts=None, cap=None):
        if n is None:
            # ---- random generation path, mirrors verify_statements.py ----
            self.n = int(rng.integers(2, 7))     # groups: 2..6
            self.k = int(rng.integers(2, 5))     # faculty: 2..4
            self.m = int(rng.integers(3, 7))     # topics: 3..6
            self.T = list(range(self.m))
            self.EXT = self.k

            self.Tg = []
            for g in range(self.n):
                size = min(int(rng.integers(1, 4)), self.m)
                self.Tg.append(set(rng.choice(self.m, size=size, replace=False).tolist()))

            self.Ts = []
            for s in range(self.k):
                size = min(int(rng.integers(0, 5)), self.m)
                if size == 0:
                    self.Ts.append(set(self.T))
                else:
                    self.Ts.append(set(rng.choice(self.m, size=size, replace=False).tolist()))

            self.cap = [int(rng.integers(0, 4)) for _ in range(self.k)]
        else:
            # ---- explicit construction, for edge cases ----
            self.n, self.k, self.m = n, k, m
            self.T = list(range(m))
            self.EXT = k
            self.Tg = [set(s) for s in Tg]
            self.Ts = [set(s) for s in Ts]
            self.cap = list(cap)

        self.w = [[len(self.Tg[g] & self.Ts[s]) for s in range(self.k)] for g in range(self.n)]
        self.M = 1 + sum(max(self.w[g]) for g in range(self.n))

        self.opts = []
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
        O = [set() for _ in range(self.n)]
        for combo in Xstar:
            for g, s in enumerate(combo):
                O[g].add(s)
        D = set(g for g in range(self.n) if len(O[g]) >= 2)
        return feas, Wstar, Xstar, O, D


# ---------------------------------------------------------------------------
# Flow network N
# ---------------------------------------------------------------------------
def build_network(inst):
    n, k = inst.n, inst.k
    SRC = 0
    G = lambda g: 1 + g
    S = lambda s: 1 + n + s
    FEXT = 1 + n + k
    Z = 2 + n + k
    NUM_NODES = 3 + n + k

    arcs = []  # dict: u, v, cap, cost, kind, g, s(optional)
    for g in range(n):
        arcs.append(dict(u=SRC, v=G(g), cap=1, cost=0.0, kind='src', g=g))
    for g in range(n):
        for s in inst.opts[g]:
            if s == inst.EXT:
                arcs.append(dict(u=G(g), v=FEXT, cap=1, cost=0.0, kind='gext', g=g, s=inst.EXT))
            else:
                arcs.append(dict(u=G(g), v=S(s), cap=1, cost=-inst.val(g, s), kind='gs', g=g, s=s))
    for s in range(k):
        arcs.append(dict(u=S(s), v=Z, cap=inst.cap[s], cost=0.0, kind='sz', s=s))
    arcs.append(dict(u=FEXT, v=Z, cap=n, cost=0.0, kind='fz'))
    return dict(SRC=SRC, Z=Z, FEXT=FEXT, G=G, S=S, NUM_NODES=NUM_NODES, arcs=arcs)


def solve_mincost_flow(inst, net):
    n = inst.n
    arcs = net['arcs']
    NUM_NODES = net['NUM_NODES']
    m_arcs = len(arcs)
    A_eq = np.zeros((NUM_NODES, m_arcs))
    b_eq = np.zeros(NUM_NODES)
    for j, a in enumerate(arcs):
        A_eq[a['v'], j] += 1.0   # inflow to v
        A_eq[a['u'], j] -= 1.0   # outflow from u
    b_eq[net['SRC']] = -n
    b_eq[net['Z']] = n
    c = np.array([a['cost'] for a in arcs])
    bounds = [(0, a['cap']) for a in arcs]
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    return res, A_eq, b_eq, c


# ---------------------------------------------------------------------------
# Tarjan SCC (hand-rolled, no networkx)
# ---------------------------------------------------------------------------
def tarjan_scc(num_nodes, adj):
    index_counter = [0]
    stack = []
    on_stack = [False] * num_nodes
    indices = [-1] * num_nodes
    low = [0] * num_nodes
    comp = [-1] * num_nodes
    comp_id = [0]

    sys.setrecursionlimit(10000)

    def strongconnect(v):
        work = [(v, iter(adj[v]))]
        indices[v] = index_counter[0]
        low[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack[v] = True

        while work:
            node, it = work[-1]
            advanced = False
            for w in it:
                if indices[w] == -1:
                    indices[w] = index_counter[0]
                    low[w] = index_counter[0]
                    index_counter[0] += 1
                    stack.append(w)
                    on_stack[w] = True
                    work.append((w, iter(adj[w])))
                    advanced = True
                    break
                elif on_stack[w]:
                    low[node] = min(low[node], indices[w])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == indices[node]:
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    comp[w] = comp_id[0]
                    if w == node:
                        break
                comp_id[0] += 1

    for v in range(num_nodes):
        if indices[v] == -1:
            strongconnect(v)
    return comp


# ---------------------------------------------------------------------------
# BFS on zero-reduced-cost residual arcs (returns parent pointers)
# ---------------------------------------------------------------------------
def bfs_zero_cost(num_nodes, zero_adj, src):
    parent = {src: None}
    parent_arc = {}
    q = [src]
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        for (v, arc_ref) in zero_adj[u]:
            if v not in parent:
                parent[v] = u
                parent_arc[v] = arc_ref
                q.append(v)
    return parent, parent_arc


def reconstruct_path(parent, parent_arc, src, dst):
    if dst not in parent:
        return None
    nodes = [dst]
    arcs_used = []
    cur = dst
    while cur != src:
        arcs_used.append(parent_arc[cur])
        cur = parent[cur]
        nodes.append(cur)
    nodes.reverse()
    arcs_used.reverse()
    return nodes, arcs_used


# ---------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------
counters = dict(
    instances_processed=0,
    instances_skipped_noninteger=0,
    instances_skipped_lp_fail=0,

    L2_rc_checked=0,
    L2_rc_maxviol=0.0,          # most negative (should-be->=0) reduced cost found
    L2_rc_fail=0,               # instances with a violation beyond tolerance

    L3_pairs_checked=0,
    L3_mismatch=0,

    L4_pairs_checked=0,
    L4_mismatch_vs_L3=0,
    L4_mismatch_vs_bruteforce=0,

    L5_augment_checked=0,
    L5_augment_fail_not_integral=0,
    L5_augment_fail_infeasible=0,
    L5_augment_fail_not_in_X=0,
    L5_augment_fail_wrong_objective=0,
    L5_augment_fail_target_not_set=0,

    L6_cycles_total=0,
    L6_through_sink=0,
    L6_through_source=0,
)


def run_one(inst, tag):
    n, k = inst.n, inst.k
    feas, Wstar, Xstar, O_bf, D_bf = inst.brute_force()

    net = build_network(inst)
    arcs = net['arcs']
    NUM_NODES = net['NUM_NODES']
    SRC, Z, FEXT, G, S = net['SRC'], net['Z'], net['FEXT'], net['G'], net['S']

    res, A_eq, b_eq, c = solve_mincost_flow(inst, net)
    if not res.success:
        counters['instances_skipped_lp_fail'] += 1
        return

    # LP objective should equal -Wstar
    if abs((-res.fun) - Wstar) > 1e-4:
        print(f"  [{tag}] WARNING: LP optimum {-res.fun} != brute-force W* {Wstar}")

    x = res.x
    x_round = np.round(x)
    if np.max(np.abs(x - x_round)) > INT_TOL:
        counters['instances_skipped_noninteger'] += 1
        print(f"  [{tag}] WARNING: LP solution not integral (max frac dev "
              f"{np.max(np.abs(x - x_round)):.2e}); skipping instance")
        return
    x = x_round

    counters['instances_processed'] += 1

    # node potentials pi = -y_eq  (equality flow-conservation duals)
    y_eq = np.asarray(res.eqlin.marginals)
    pi = -y_eq

    # reduced cost per arc j (forward direction u->v): c_uv - pi_u + pi_v
    rc = np.array([arcs[j]['cost'] - pi[arcs[j]['u']] + pi[arcs[j]['v']] for j in range(len(arcs))])
    # sanity cross-check against the A_eq/y_eq formula used in verify_statements.py
    rc_direct = c - A_eq.T @ y_eq
    if np.max(np.abs(rc - rc_direct)) > 1e-6:
        print(f"  [{tag}] WARNING: potential-based reduced cost disagrees with "
              f"A_eq^T y formula (max diff {np.max(np.abs(rc - rc_direct)):.2e})")

    # ---------------- build residual network R(x*) ----------------
    # residual arc list: (u, v, reduced_cost, arc_index, direction)
    residual = []  # tuples (u, v, rcost, j, 'fwd'/'bwd')
    for j, a in enumerate(arcs):
        u, v, cap = a['u'], a['v'], a['cap']
        if x[j] < cap - INT_TOL:  # forward residual arc available
            residual.append((u, v, rc[j], j, 'fwd'))
        if x[j] > INT_TOL:        # backward residual arc available
            residual.append((v, u, -rc[j], j, 'bwd'))

    # L2: reduced costs must be nonnegative on every residual arc
    for (u, v, rcost, j, direction) in residual:
        counters['L2_rc_checked'] += 1
        if rcost < counters['L2_rc_maxviol']:
            # store the most negative value seen (want max violation magnitude)
            pass
        viol = -rcost  # positive means rc<0, a violation
        if viol > counters['L2_rc_maxviol']:
            counters['L2_rc_maxviol'] = viol
    worst_this_instance = 0.0
    for (u, v, rcost, j, direction) in residual:
        worst_this_instance = max(worst_this_instance, -rcost)
    if worst_this_instance > RC_TOL:
        counters['L2_rc_fail'] += 1

    # ---------------- zero-reduced-cost subgraph & adjacency ----------------
    zero_adj = [[] for _ in range(NUM_NODES)]
    full_adj = [[] for _ in range(NUM_NODES)]
    for (u, v, rcost, j, direction) in residual:
        full_adj[u].append(v)
        if abs(rcost) < RC_TOL:
            zero_adj[u].append((v, (u, v, j, direction)))

    # SCC of the zero-reduced-cost subgraph (only zero-cost arcs define edges;
    # isolated nodes are trivially their own SCC)
    comp = tarjan_scc(NUM_NODES, zero_adj_list_only(zero_adj, NUM_NODES))

    # x*_gs lookup
    x_gs = {}
    for j, a in enumerate(arcs):
        if a['kind'] in ('gs', 'gext'):
            x_gs[(a['g'], a['s'])] = x[j]

    def node_of(s):
        return FEXT if s == inst.EXT else S(s)

    # ---------------- L3: SCC-based O_g, compare to brute force ----------------
    O_L3 = [set() for _ in range(n)]
    for g in range(n):
        for s in inst.opts[g]:
            counters['L3_pairs_checked'] += 1
            in_O_L3 = (x_gs[(g, s)] > 0.5) or (comp[G(g)] == comp[node_of(s)])
            if in_O_L3:
                O_L3[g].add(s)
            gt = s in O_bf[g]
            if in_O_L3 != gt:
                counters['L3_mismatch'] += 1

    # ---------------- L4: direct cycle criterion via BFS ----------------
    # cache one BFS per source node s actually needed
    bfs_cache = {}

    for g in range(n):
        for s in inst.opts[g]:
            if x_gs[(g, s)] > 0.5:
                continue  # trivial case, already in O_g
            counters['L4_pairs_checked'] += 1
            sn = node_of(s)
            gn = G(g)

            # need g->s itself to be a zero-cost forward residual arc
            gs_arc_idx = None
            for j, a in enumerate(arcs):
                if a['kind'] in ('gs', 'gext') and a['g'] == g and a['s'] == s:
                    gs_arc_idx = j
                    break
            gs_zero = abs(rc[gs_arc_idx]) < RC_TOL

            if sn not in bfs_cache:
                bfs_cache[sn] = bfs_zero_cost(NUM_NODES, zero_adj, sn)
            parent, parent_arc = bfs_cache[sn]
            path = reconstruct_path(parent, parent_arc, sn, gn) if gn in parent else None

            in_O_L4 = gs_zero and (path is not None)

            in_O_L3 = (comp[gn] == comp[sn])  # (x*_gs=0 here, so no trivial term)
            gt = s in O_bf[g]
            if in_O_L4 != in_O_L3:
                counters['L4_mismatch_vs_L3'] += 1
                if counters['L4_mismatch_vs_L3'] <= 8:
                    print(f"    DEBUG L3vsL4 mismatch [{tag}] g={g} s={s}: L3(SCC)={in_O_L3} "
                          f"L4(cycle)={in_O_L4} brute_force={gt} "
                          f"rc(g->s)={rc[gs_arc_idx]:.4g} gs_zero={gs_zero} "
                          f"path_exists={path is not None}")

            if in_O_L4 != gt:
                counters['L4_mismatch_vs_bruteforce'] += 1

            if in_O_L4:
                counters['L6_cycles_total'] += 1
                full_nodes = [gn] + path[0]  # g -> s -> ... -> g
                if Z in full_nodes:
                    counters['L6_through_sink'] += 1
                if SRC in full_nodes:
                    counters['L6_through_source'] += 1

                # ---------------- L5: augmentation check ----------------
                counters['L5_augment_checked'] += 1
                x_aug = x.copy()
                # cycle arcs: g->s (forward, gs_arc_idx) then path[1] (arcs s->...->g)
                cycle_arc_refs = [(gn, sn, gs_arc_idx, 'fwd')] + path[1]
                ok_integral = True
                for (uu, vv, jj, dirn) in cycle_arc_refs:
                    if dirn == 'fwd':
                        x_aug[jj] += 1
                        if x_aug[jj] > arcs[jj]['cap'] + INT_TOL:
                            ok_integral = False
                    else:
                        x_aug[jj] -= 1
                        if x_aug[jj] < -INT_TOL:
                            ok_integral = False
                if not ok_integral or np.max(np.abs(x_aug - np.round(x_aug))) > INT_TOL:
                    counters['L5_augment_fail_not_integral'] += 1
                    continue
                x_aug = np.round(x_aug)

                # feasibility: flow conservation + bounds
                feasible = True
                if np.max(np.abs(A_eq @ x_aug - b_eq)) > 1e-6:
                    feasible = False
                for j, a in enumerate(arcs):
                    if x_aug[j] < -INT_TOL or x_aug[j] > a['cap'] + INT_TOL:
                        feasible = False
                if not feasible:
                    counters['L5_augment_fail_infeasible'] += 1
                    continue

                # translate to an assignment and check it's in X with same W
                combo = [None] * n
                for j, a in enumerate(arcs):
                    if a['kind'] in ('gs', 'gext') and x_aug[j] > 0.5:
                        combo[a['g']] = a['s']
                if any(v is None for v in combo):
                    counters['L5_augment_fail_not_in_X'] += 1
                    continue
                combo = tuple(combo)
                cnt = [0] * k
                assign_ok = True
                for gg, ss in enumerate(combo):
                    if ss != inst.EXT:
                        cnt[ss] += 1
                if any(cnt[ss] > inst.cap[ss] for ss in range(k)):
                    assign_ok = False
                if not assign_ok:
                    counters['L5_augment_fail_not_in_X'] += 1
                    continue
                w_aug = sum(inst.val(gg, ss) for gg, ss in enumerate(combo))
                if abs(w_aug - Wstar) > 1e-6:
                    counters['L5_augment_fail_wrong_objective'] += 1
                    continue
                if combo[g] != s:
                    counters['L5_augment_fail_target_not_set'] += 1
                    continue
                # all good


def zero_adj_list_only(zero_adj, num_nodes):
    return [[v for (v, ref) in zero_adj[u]] for u in range(num_nodes)]


# ---------------------------------------------------------------------------
# Edge-case instances
# ---------------------------------------------------------------------------
edge_cases = []

# (1) supervisor with capacity 0
edge_cases.append(("cap0", Instance(
    n=3, k=2, m=3,
    Tg=[{0, 1}, {1}, {0, 2}],
    Ts=[{0, 1, 2}, {0, 1, 2}],
    cap=[0, 2],
)))

# (2) group whose only option is external f (topics disjoint from all faculty)
edge_cases.append(("only_ext", Instance(
    n=3, k=2, m=4,
    Tg=[{3}, {0}, {1}],   # group 0's topic {3} shared with nobody
    Ts=[{0, 1}, {0, 2}],
    cap=[1, 1],
)))

# (3) a supervisor with free capacity in every optimum (capacity slack: high
#     capacity, few groups actually want that supervisor)
edge_cases.append(("free_cap", Instance(
    n=2, k=2, m=3,
    Tg=[{0}, {0}],
    Ts=[{0}, {0, 1, 2}],
    cap=[5, 5],   # both supervisors have far more capacity than 2 groups need
)))

# (4) all groups identical
edge_cases.append(("all_identical", Instance(
    n=3, k=2, m=3,
    Tg=[{0, 1}, {0, 1}, {0, 1}],
    Ts=[{0, 1, 2}, {0, 1, 2}],
    cap=[2, 2],
)))

# (5) n = 1
edge_cases.append(("n1", Instance(
    n=1, k=2, m=3,
    Tg=[{0, 1}],
    Ts=[{0, 1, 2}, {0}],
    cap=[1, 1],
)))

# (6) n = 1, only external option
edge_cases.append(("n1_only_ext", Instance(
    n=1, k=1, m=2,
    Tg=[{1}],
    Ts=[{0}],
    cap=[1],
)))

# (7) combined: cap-0 supervisor + all-identical groups + one supervisor
#     with slack in every optimum
edge_cases.append(("combined", Instance(
    n=4, k=3, m=3,
    Tg=[{0, 1}, {0, 1}, {0, 1}, {0, 1}],
    Ts=[{0, 1, 2}, {0, 1, 2}, {2}],
    cap=[0, 5, 1],
)))


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
print(f"Seed: {SEED}, random instances: {N_RANDOM}, edge cases: {len(edge_cases)}")
print()

for tag, inst in edge_cases:
    run_one(inst, tag=f"edge:{tag}")

for i in range(N_RANDOM):
    inst = Instance(rng)
    run_one(inst, tag=f"rand{i}")

print()
print(f"Instances processed (integral LP solution obtained): {counters['instances_processed']} "
      f"/ {N_RANDOM + len(edge_cases)}")
print(f"  skipped, LP solve failed: {counters['instances_skipped_lp_fail']}")
print(f"  skipped, LP solution non-integral beyond tol: {counters['instances_skipped_noninteger']}")
print()

l2_status = "PASS" if counters['L2_rc_fail'] == 0 else f"FAIL ({counters['L2_rc_fail']} instances)"
print("L2  reduced costs nonnegative on every residual arc of R(x*):")
print(f"    checked {counters['L2_rc_checked']} residual arcs across all processed instances; "
      f"max violation (should be <=0, i.e. most-negative reduced cost found, reported as "
      f"positive magnitude) = {counters['L2_rc_maxviol']:.3e}; {l2_status}")
print()

l3_status = f"INFORMATION ONLY, {counters['L3_mismatch']} pairs disagree: without the condition on the arc itself the component test is not sufficient, as the paper states"
print("L3  O_g via SCC of zero-reduced-cost subgraph vs brute-force O_g:")
print(f"    checked {counters['L3_pairs_checked']} admissible (g,s) pairs; {l3_status}")
print()

l4a_status = f"information only, {counters['L4_mismatch_vs_L3']} pairs disagree"
l4b_status = "PASS" if counters['L4_mismatch_vs_bruteforce'] == 0 else f"FAIL ({counters['L4_mismatch_vs_bruteforce']} mismatches)"
print("L4  direct cycle criterion (BFS on zero-cost residual arcs) vs L3 vs brute force:")
print(f"    checked {counters['L4_pairs_checked']} pairs with x*_gs=0; "
      f"vs L3: {l4a_status}; vs brute force: {l4b_status}")
print()

l5_fail = (counters['L5_augment_fail_not_integral'] + counters['L5_augment_fail_infeasible'] +
           counters['L5_augment_fail_not_in_X'] + counters['L5_augment_fail_wrong_objective'] +
           counters['L5_augment_fail_target_not_set'])
print("L5  augmentation around a found zero-cost cycle stays in X with same objective:")
print(f"    checked {counters['L5_augment_checked']} augmentations; "
      f"{'PASS' if l5_fail == 0 else f'FAIL ({l5_fail} failures)'}")
print(f"    breakdown: not_integral={counters['L5_augment_fail_not_integral']}, "
      f"infeasible={counters['L5_augment_fail_infeasible']}, "
      f"not_in_X={counters['L5_augment_fail_not_in_X']}, "
      f"wrong_objective={counters['L5_augment_fail_wrong_objective']}, "
      f"target_not_set={counters['L5_augment_fail_target_not_set']}")
print()

print("L6  how often zero-cost cycles pass through sink z / source a:")
print(f"    total zero-cost cycles found: {counters['L6_cycles_total']}; "
      f"through sink z: {counters['L6_through_sink']} "
      f"({100.0*counters['L6_through_sink']/max(1,counters['L6_cycles_total']):.1f}%); "
      f"through source a: {counters['L6_through_source']} "
      f"({100.0*counters['L6_through_source']/max(1,counters['L6_cycles_total']):.1f}%)")
print()

any_fail = (counters['L2_rc_fail'] > 0 or counters['L4_mismatch_vs_bruteforce'] > 0 or
            l5_fail > 0)
print("OVERALL:", "PASS - all checks of the lemma (L2, L4, L5) passed" if not any_fail else "FAIL - see per-check counts above")
if counters['instances_skipped_noninteger'] > 0 or counters['instances_skipped_lp_fail'] > 0:
    print("NOTE: some instances were skipped (see counts above) and excluded from all check counts.")
