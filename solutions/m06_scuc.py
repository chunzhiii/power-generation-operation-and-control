"""Module 6 reference solutions: the SCUC capstone (Sections 4.3, 8.12, 11.11)."""
from copy import deepcopy

import numpy as np
import pyomo.environ as pyo

from powerlab import solve
from powerlab.cases import bus_loads, format_schedule
from solutions.m02_dc_network import bus_index, lodf_matrix, n1_screen, ptdf_matrix


def _f(u, p):
    return u["a"] + u["b"] * p + u["c"] * p * p


def build_scuc(case, network="n1", n_points=11, emergency_factor=1.25, reserve=False, cuts=None):
    """Exercise 6.1: the whole SCUC model.

    network: "none" | "base" | "n1" (every monitored/outaged pair, every hour).
    cuts:    optional {hour: [(monitored, outaged), ...]} used by the lazy version.
    reserve: if True, the units left after any single unit trips can cover its output.

    The status in hour 0 is free and carries no start-up cost.
    """
    gens, lines = case["gens"], case["lines"]
    G, T, n = list(gens), case["hours"], len(lines)
    idx = bus_index(case)
    H, L = ptdf_matrix(case), lodf_matrix(case)
    m = pyo.ConcreteModel()
    m.u = pyo.Var(G, T, within=pyo.Binary)
    m.v = pyo.Var(G, T, within=pyo.UnitInterval)
    m.w = pyo.Var(G, T, within=pyo.UnitInterval)
    m.p = pyo.Var(G, T, bounds=(0, None))
    m.F = pyo.Var(G, T, bounds=(0, None))
    m.c = pyo.ConstraintList()
    for g in G:
        u = gens[g]
        for t in T:
            m.c.add(m.p[g, t] <= u["pmax"] * m.u[g, t])
            m.c.add(m.p[g, t] >= u["pmin"] * m.u[g, t])
            for x in np.linspace(u["pmin"], u["pmax"], n_points):
                m.c.add(m.F[g, t] >= (u["a"] - u["c"] * x * x) * m.u[g, t] + (u["b"] + 2 * u["c"] * x) * m.p[g, t])
            if t == T[0]:
                m.v[g, t].fix(0)
                m.w[g, t].fix(0)
            else:
                m.c.add(m.u[g, t] - m.u[g, t - 1] == m.v[g, t] - m.w[g, t])
                m.c.add(sum(m.v[g, s] for s in range(max(T[0], t - u["min_up"] + 1), t + 1)) <= m.u[g, t])
                m.c.add(sum(m.w[g, s] for s in range(max(T[0], t - u["min_down"] + 1), t + 1)) <= 1 - m.u[g, t])

    def flow(l, t):
        d = bus_loads(case, t)
        return sum(H[l, idx[g]] * m.p[g, t] for g in G) - sum(H[l, idx[b]] * mw for b, mw in d.items())

    m.balance = pyo.Constraint(T, rule=lambda m, t: sum(m.p[g, t] for g in G) == case["system_load"][t])
    if network in ("base", "n1"):
        m.up = pyo.Constraint(range(n), T, rule=lambda m, l, t: flow(l, t) <= lines[l]["rate"])
        m.lo = pyo.Constraint(range(n), T, rule=lambda m, l, t: flow(l, t) >= -lines[l]["rate"])
    triples = []
    if network == "n1":
        triples = [(l, k, t) for t in T for l in range(n) for k in range(n) if l != k]
    if cuts:
        triples += [(l, k, t) for t, pairs in cuts.items() for l, k in pairs]
    if triples:
        def post(l, k, t):
            return flow(l, t) + L[l, k] * flow(k, t)
        m.cup = pyo.Constraint(triples, rule=lambda m, l, k, t: post(l, k, t) <= emergency_factor * lines[l]["rate"])
        m.clo = pyo.Constraint(triples, rule=lambda m, l, k, t: post(l, k, t) >= -emergency_factor * lines[l]["rate"])
    m.triples = triples
    if reserve:
        m.r = pyo.Var(G, T, bounds=(0, None))
        for t in T:
            for g in G:
                m.c.add(m.r[g, t] <= gens[g]["pmax"] * m.u[g, t] - m.p[g, t])
                m.c.add(sum(m.r[j, t] for j in G if j != g) >= m.p[g, t])
    m.cost = pyo.Objective(expr=sum(m.F[g, t] + gens[g]["startup"] * m.v[g, t] for g in G for t in T))
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    return m


def solve_scuc(case, network="n1", **kwargs):
    """Exercise 6.1: build, solve, and return the schedule."""
    m = build_scuc(case, network, **kwargs)
    res = solve(m)
    if not res.optimal:
        return dict(feasible=False, status=res.status)
    return dict(
        feasible=True,
        status=res.status,
        cost=pyo.value(m.cost),
        u={k: round(m.u[k].value) for k in m.u},
        p={k: m.p[k].value for k in m.p},
        model=m,
    )


def rating_sweep(scales, peak=300.0):
    """Exercise 6.2: is N-1 feasible at each rating scale?"""
    from powerlab.cases import case6_scuc
    return {s: solve_scuc(case6_scuc(rating_scale=s, peak=peak), "n1") for s in scales}


def lazy_scuc(case, n_points=11, emergency_factor=1.25, max_rounds=50):
    """Exercise 6.3: iterative constraint search around the MILP."""
    cuts, rounds = {}, 0
    while rounds < max_rounds:
        rounds += 1
        sol = solve_scuc(case, "base", n_points=n_points, emergency_factor=emergency_factor, cuts=cuts)
        if not sol["feasible"]:
            return dict(feasible=False, rounds=rounds, cuts=cuts)
        added = 0
        for t in case["hours"]:
            inj = np.zeros(len(case["buses"]))
            idx = bus_index(case)
            for g in case["gens"]:
                inj[idx[g]] += sol["p"][g, t]
            for b, mw in bus_loads(case, t).items():
                inj[idx[b]] -= mw
            flows = ptdf_matrix(case) @ inj
            v = n1_screen(case, flows, emergency_factor)
            if v:
                cuts.setdefault(t, []).append((v[0]["monitored"], v[0]["outage"]))
                added += 1
        if added == 0:
            return dict(feasible=True, cost=sol["cost"], u=sol["u"], p=sol["p"], rounds=rounds,
                        n_cuts=sum(len(c) for c in cuts.values()), cuts=cuts)
    raise RuntimeError("lazy SCUC did not converge")


def price_schedule(case, sol, network="n1", n_points=11, emergency_factor=1.25):
    """Exercise 6.4: freeze the commitment, re-solve as an LP, read hourly LMPs."""
    m = build_scuc(case, network, n_points=n_points, emergency_factor=emergency_factor)
    for k, val in sol["u"].items():
        m.u[k].fix(val)
    res = solve(m)
    if not res.optimal:
        raise ValueError(f"pricing LP failed: {res.status}")
    idx = bus_index(case)
    H, L = ptdf_matrix(case), lodf_matrix(case)
    lmp = {}
    for t in case["hours"]:
        for b in case["buses"]:
            i = idx[b]
            val = m.dual[m.balance[t]]
            if network in ("base", "n1"):
                val += sum((m.dual[m.up[l, t]] + m.dual[m.lo[l, t]]) * H[l, i] for l in range(len(case["lines"])))
            for l, k, tt in m.triples:
                if tt == t:
                    val += (m.dual[m.cup[l, k, t]] + m.dual[m.clo[l, k, t]]) * (H[l, i] + L[l, k] * H[k, i])
            lmp[b, t] = val
    return dict(cost=pyo.value(m.cost), lmp=lmp, p={k: m.p[k].value for k in m.p})


def settle(case, sol, prices):
    """Exercise 6.5: energy revenue, as-offered cost, and make-whole uplift by unit."""
    out = {}
    for g, u in case["gens"].items():
        revenue = sum(prices["lmp"][g, t] * prices["p"][g, t] for t in case["hours"])
        # True quadratic production cost for hours on; start-up on each 0 -> 1 transition.
        production = sum(_f(u, prices["p"][g, t]) for t in case["hours"] if sol["u"][g, t])
        starts = sum(1 for t in case["hours"][1:] if sol["u"][g, t] and not sol["u"][g, t - 1])
        cost = production + starts * u["startup"]
        out[g] = dict(revenue=revenue, cost=cost, starts=starts, uplift=max(0.0, cost - revenue),
                      margin=revenue - cost)
    return out


def outage_flows_case(case, out_line):
    """A copy of the case with line `out_line` removed."""
    c = deepcopy(case)
    del c["lines"][out_line]
    return c


def stress_test(case, sol, out_line, hours, emergency_factor=1.25):
    """Exercise 6.7: keep the commitment, lose a line, re-dispatch, and count overload MWh."""
    c = outage_flows_case(case, out_line)
    G, n = list(c["gens"]), len(c["lines"])
    H, idx = ptdf_matrix(c), bus_index(c)
    overload, per_hour = 0.0, {}
    no_redispatch = 0.0
    for t in hours:
        d = bus_loads(c, t)
        for l in range(n):
            f = sum(H[l, idx[g]] * sol["p"][g, t] for g in G) - sum(H[l, idx[b]] * mw for b, mw in d.items())
            no_redispatch += max(0.0, abs(f) - emergency_factor * c["lines"][l]["rate"])
    for t in hours:
        m = pyo.ConcreteModel()
        on = [g for g in G if sol["u"][g, t]]
        m.p = pyo.Var(on, bounds=lambda m, g: (c["gens"][g]["pmin"], c["gens"][g]["pmax"]))
        m.s = pyo.Var(range(n), bounds=(0, None))
        m.bal = pyo.Constraint(expr=sum(m.p[g] for g in on) == c["system_load"][t])
        d = bus_loads(c, t)
        def flow(l):
            return sum(H[l, idx[g]] * m.p[g] for g in on) - sum(H[l, idx[b]] * mw for b, mw in d.items())
        m.up = pyo.Constraint(range(n), rule=lambda m, l: flow(l) <= emergency_factor * c["lines"][l]["rate"] + m.s[l])
        m.lo = pyo.Constraint(range(n), rule=lambda m, l: flow(l) >= -emergency_factor * c["lines"][l]["rate"] - m.s[l])
        m.o = pyo.Objective(expr=sum(1e4 * m.s[l] for l in range(n)) + sum(c["gens"][g]["b"] * m.p[g] for g in on))
        res = solve(m)
        if not res.optimal:
            per_hour[t] = None
            continue
        mw = sum(m.s[l].value for l in range(n))
        per_hour[t] = mw
        overload += mw
    return dict(overload_mwh=overload, per_hour=per_hour, no_redispatch_mwh=no_redispatch)


ANSWERS = {
    "6.1": "Network limits move generation toward the load side, so they can replace the cheapest commitment "
    "(units 2+3) with a different pair (units 1+2). N-1 limits then require unit 3 during the peak as well, "
    "because the post-outage flow has to be held down in advance by re-positioning units.",
    "6.2": "A rating change can flip the answer from infeasible to feasible, and the cost changes in steps. "
    "With a real system an infeasible security problem means the data is wrong or operators must take an "
    "emergency action, which is why production models use penalty slacks.",
    "6.3": "Few of the possible constraints ever bind. Generating them on demand gives the same optimum "
    "with far fewer rows, as in the book's ICS, and is standard practice for large SCUC.",
    "6.4": "LMPs don't exist for a MILP as such, since integer problems have no duals. Fixing the binaries and "
    "solving the LP is one common convention. The LP's objective equals the MILP's because it is the same "
    "solution with the commitment no longer free. Prices separate in the hours when a line or security "
    "constraint binds, and are uniform when none does, as in the early morning. Binding starts around hour 10, "
    "before unit 3 comes on in hour 12, so congestion and commitment aren't the same thing. Other conventions, "
    "such as convex-hull or fast-start pricing, let commitment costs influence the price, which usually "
    "raises LMPs and reduces uplift.",
    "6.5": "Marginal prices do not recover start-up and no-load costs, so an optimal commitment can lose money "
    "at LMPs. A unit committed for security is the classic case. Make-whole (uplift) payments cover the "
    "shortfall, and they are paid outside the energy price.",
    "6.6": "Line security and generation reserve are different requirements. N-1 line limits say nothing about "
    "losing a generator, so the reserve constraint can add commitment even where lines are fine. This reserve "
    "is a system total, so it may be stranded behind a congested line, as in Example 4C. To model "
    "deliverability, add reserve zones with their own requirements, or flow limits for each generator outage "
    "using the pickup factors from Exercise 2.6.",
    "6.7": "The N-1 schedule costs about $1,629 per day more than the base schedule and has no overload in either "
    "measure, but that zero is true by construction: it is exactly what its constraints demand. The base schedule "
    "shows some overload, and more when dispatch can't respond. Instant re-dispatch is optimistic, since "
    "units need time to ramp. These overload totals add up 11 mutually exclusive outages, so a real 'would "
    "you pay' answer needs outage probabilities and a cost for each overload, which this data doesn't have. "
    "Generator outages and simultaneous failures are also untested.",
}
