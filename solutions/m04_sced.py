"""Module 4 reference solutions: security-constrained dispatch (Sections 7.4, 8.12)."""
import numpy as np
import pyomo.environ as pyo

from powerlab import solve
from solutions.m02_dc_network import bus_index, lodf_matrix, n1_screen, ptdf_matrix


def _cost(u, p):
    return u["a"] + u["b"] * p + u["c"] * p * p


def solve_scopf(case, contingencies=(), emergency_factor=1.25):
    """Exercise 4.1: DCOPF plus post-contingency limits for (monitored, outaged) pairs."""
    gens, buses, lines = case["gens"], case["buses"], case["lines"]
    idx = bus_index(case)
    H = ptdf_matrix(case)
    L = lodf_matrix(case)
    m = pyo.ConcreteModel()
    m.P = pyo.Var(gens.keys(), bounds=lambda m, g: (gens[g]["pmin"], gens[g]["pmax"]))
    inj = {b: (m.P[b] if b in gens else 0.0) - case["load"][b] for b in buses}
    flow = {l: sum(H[l, idx[b]] * inj[b] for b in buses) for l in range(len(lines))}
    m.balance = pyo.Constraint(expr=sum(m.P[g] for g in gens) == sum(case["load"].values()))
    limited = [l for l, ln in enumerate(lines) if np.isfinite(ln["rate"])]
    m.upper = pyo.Constraint(limited, rule=lambda m, l: flow[l] <= lines[l]["rate"])
    m.lower = pyo.Constraint(limited, rule=lambda m, l: flow[l] >= -lines[l]["rate"])
    pairs = list(contingencies)
    post = {(l, k): flow[l] + L[l, k] * flow[k] for l, k in pairs}
    m.cont_upper = pyo.Constraint(pairs, rule=lambda m, l, k: post[l, k] <= emergency_factor * lines[l]["rate"])
    m.cont_lower = pyo.Constraint(pairs, rule=lambda m, l, k: post[l, k] >= -emergency_factor * lines[l]["rate"])
    m.cost = pyo.Objective(expr=sum(_cost(gens[g], m.P[g]) for g in gens))
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    res = solve(m)
    if not res.optimal:
        return dict(feasible=False, status=res.status)
    energy = m.dual[m.balance]
    mu = {l: m.dual[m.upper[l]] + m.dual[m.lower[l]] for l in limited}
    mu_c = {p: m.dual[m.cont_upper[p]] + m.dual[m.cont_lower[p]] for p in pairs}
    # Shift factor of a post-contingency flow = PTDF row l + LODF(l,k) * PTDF row k.
    lmp = {}
    for b in buses:
        i = idx[b]
        lmp[b] = energy + sum(mu[l] * H[l, i] for l in mu) + sum(
            mu_c[l, k] * (H[l, i] + L[l, k] * H[k, i]) for l, k in pairs
        )
    return dict(
        feasible=True,
        P={g: pyo.value(m.P[g]) for g in gens},
        flow=np.array([pyo.value(flow[l]) for l in range(len(lines))]),
        energy=energy, mu=mu, mu_c=mu_c, lmp=lmp,
        cost=pyo.value(m.cost),
    )


def scopf_iterative(case, emergency_factor=1.25, max_iter=50):
    """Exercise 4.2: the book's iterative constraint search (ICS)."""
    active, history = [], []
    for _ in range(max_iter):
        sol = solve_scopf(case, active, emergency_factor)
        if not sol["feasible"]:
            return dict(solution=sol, active=active, history=history, converged=False)
        violations = n1_screen(case, sol["flow"], emergency_factor)
        if not violations:
            return dict(solution=sol, active=active, history=history, converged=True)
        worst = violations[0]
        active.append((worst["monitored"], worst["outage"]))
        history.append(worst)
    return dict(solution=sol, active=active, history=history, converged=False)


def scopf_all_pairs(case, emergency_factor=1.25):
    """Exercise 4.3: write out every (monitored, outaged) pair up front."""
    n = len(case["lines"])
    pairs = [(l, k) for l in range(n) for k in range(n) if l != k]
    return solve_scopf(case, pairs, emergency_factor), len(pairs)


def area_import(case, flows, area_buses):
    """Exercise 4.4: net import into a set of buses over the lines crossing its boundary."""
    total = 0.0
    for l, line in enumerate(case["lines"]):
        if line["f"] in area_buses and line["t"] not in area_buses:
            total -= flows[l]
        elif line["t"] in area_buses and line["f"] not in area_buses:
            total += flows[l]
    return total


def solve_scopf_soft(case, emergency_factor=1.25, penalty=1000.0):
    """Exercise 4.5: all-pairs SCED with priced slack on every post-contingency limit."""
    gens, buses, lines = case["gens"], case["buses"], case["lines"]
    idx = bus_index(case)
    H = ptdf_matrix(case)
    L = lodf_matrix(case)
    n = len(lines)
    pairs = [(l, k) for l in range(n) for k in range(n) if l != k]
    m = pyo.ConcreteModel()
    m.P = pyo.Var(gens.keys(), bounds=lambda m, g: (gens[g]["pmin"], gens[g]["pmax"]))
    m.s_base = pyo.Var(range(n), bounds=(0, None))
    m.s_cont = pyo.Var(pairs, bounds=(0, None))
    inj = {b: (m.P[b] if b in gens else 0.0) - case["load"][b] for b in buses}
    flow = {l: sum(H[l, idx[b]] * inj[b] for b in buses) for l in range(n)}
    m.balance = pyo.Constraint(expr=sum(m.P[g] for g in gens) == sum(case["load"].values()))
    m.upper = pyo.Constraint(range(n), rule=lambda m, l: flow[l] <= lines[l]["rate"] + m.s_base[l])
    m.lower = pyo.Constraint(range(n), rule=lambda m, l: flow[l] >= -lines[l]["rate"] - m.s_base[l])
    post = {(l, k): flow[l] + L[l, k] * flow[k] for l, k in pairs}
    limit = {(l, k): emergency_factor * lines[l]["rate"] for l, k in pairs}
    m.cont_upper = pyo.Constraint(pairs, rule=lambda m, l, k: post[l, k] <= limit[l, k] + m.s_cont[l, k])
    m.cont_lower = pyo.Constraint(pairs, rule=lambda m, l, k: post[l, k] >= -limit[l, k] - m.s_cont[l, k])
    energy_cost = sum(_cost(gens[g], m.P[g]) for g in gens)
    m.cost = pyo.Objective(
        expr=energy_cost + penalty * (sum(m.s_base[l] for l in range(n)) + sum(m.s_cont[p] for p in pairs))
    )
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    res = solve(m)
    if not res.optimal:
        raise ValueError(f"soft SCED failed: {res.status}")
    energy = m.dual[m.balance]
    lmp = {}
    for b in buses:
        i = idx[b]
        lmp[b] = energy + sum((m.dual[m.upper[l]] + m.dual[m.lower[l]]) * H[l, i] for l in range(n)) + sum(
            (m.dual[m.cont_upper[l, k]] + m.dual[m.cont_lower[l, k]]) * (H[l, i] + L[l, k] * H[k, i])
            for l, k in pairs
        )
    return dict(
        P={g: pyo.value(m.P[g]) for g in gens},
        violation_mw=sum(pyo.value(m.s_base[l]) for l in range(n)) + sum(pyo.value(m.s_cont[p]) for p in pairs),
        worst_violation=max(pyo.value(m.s_cont[p]) for p in pairs),
        worst_pair=max(pairs, key=lambda p: pyo.value(m.s_cont[p])),
        energy_cost=pyo.value(energy_cost),
        lmp=lmp,
    )


def _period_model(case, loads, p0=None):
    """A multi-interval SCED with base-case line limits and ramp limits."""
    gens, buses, lines = case["gens"], case["buses"], case["lines"]
    idx = bus_index(case)
    H = ptdf_matrix(case)
    T = range(len(loads))
    share = case["load_share"]
    m = pyo.ConcreteModel()
    m.P = pyo.Var(list(gens), T, bounds=lambda m, g, t: (gens[g]["pmin"], gens[g]["pmax"]))
    def flow(l, t):
        return sum(H[l, idx[g]] * m.P[g, t] for g in gens) - sum(H[l, idx[b]] * loads[t] * s for b, s in share.items())
    m.balance = pyo.Constraint(T, rule=lambda m, t: sum(m.P[g, t] for g in gens) == loads[t])
    n = len(lines)
    m.upper = pyo.Constraint(range(n), T, rule=lambda m, l, t: flow(l, t) <= lines[l]["rate"])
    m.lower = pyo.Constraint(range(n), T, rule=lambda m, l, t: flow(l, t) >= -lines[l]["rate"])
    def up(m, g, t):
        prev = (p0[g] if p0 else None) if t == 0 else m.P[g, t - 1]
        return pyo.Constraint.Skip if prev is None else m.P[g, t] - prev <= gens[g]["ramp"]
    def down(m, g, t):
        prev = (p0[g] if p0 else None) if t == 0 else m.P[g, t - 1]
        return pyo.Constraint.Skip if prev is None else prev - m.P[g, t] <= gens[g]["ramp"]
    m.ramp_up = pyo.Constraint(list(gens), T, rule=up)
    m.ramp_down = pyo.Constraint(list(gens), T, rule=down)
    m.cost = pyo.Objective(expr=sum(_cost(gens[g], m.P[g, t]) for g in gens for t in T))
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    return m


def _period_lmps(case, m, T):
    H, idx = ptdf_matrix(case), bus_index(case)
    n = len(case["lines"])
    return {
        (b, t): m.dual[m.balance[t]]
        + sum((m.dual[m.upper[l, t]] + m.dual[m.lower[l, t]]) * H[l, idx[b]] for l in range(n))
        for b in case["buses"] for t in T
    }


def sced_lookahead(case, loads, p0=None):
    """Exercise 4.6: optimize all intervals together."""
    m = _period_model(case, loads, p0)
    res = solve(m)
    if not res.optimal:
        return dict(feasible=False, status=res.status)
    T = range(len(loads))
    return dict(
        feasible=True,
        P={(g, t): pyo.value(m.P[g, t]) for g in case["gens"] for t in T},
        cost=pyo.value(m.cost),
        energy_price=[m.dual[m.balance[t]] for t in T],
        lmp=_period_lmps(case, m, T),
    )


def sced_myopic(case, loads, p0=None):
    """Exercise 4.6: optimize one interval at a time, from wherever the last one ended."""
    P, cost, price = {}, 0.0, []  # price is the reference-bus LMP in each interval
    prev = p0
    for t, load in enumerate(loads):
        r = sced_lookahead(case, [load], prev)
        if not r["feasible"]:
            return dict(feasible=False, failed_at=t, P=P, cost=cost, energy_price=price)
        prev = {g: r["P"][g, 0] for g in case["gens"]}
        P.update({(g, t): prev[g] for g in case["gens"]})
        cost += r["cost"]
        price.append(r["energy_price"][0])
    return dict(feasible=True, P=P, cost=cost, energy_price=price)


ANSWERS = {
    "4.1": "A post-contingency flow is still linear in the pre-contingency dispatch, because LODF(l,k) is a "
    "constant. So a security constraint is just another linear row with shift factor PTDF_l + LODF(l,k) * PTDF_k.",
    "4.2": "ICS adds only violated constraints and stops when the screen is clean, so it ends with the same "
    "dispatch as writing out all pairs, using 2 pairs instead of 600 on this system. The second violation "
    "appears because fixing the first moved generation, and that changed flows elsewhere in the network.",
    "4.3": "Both reach the same optimal cost. ICS is valid because a relaxation whose solution satisfies "
    "every omitted constraint is optimal for the full problem.",
    "4.4": "Security moves generation into area 1 at higher cost, which cuts the tie-line import from 197.5 "
    "to 151.2 MW, and raises cost by about $288/h. Bus 10's LMP of 28.68 exceeds every generator's marginal cost: "
    "serving one more MW there tightens the very expensive contingency constraint on line 8-10.",
    "4.5": "A real SCED has to return some dispatch, so it prices violations instead of failing. Here the LMPs "
    "scale with the penalty while the dispatch stays the same, so the prices measure the chosen penalty rather "
    "than any real cost. Bus 3's negative price at the higher penalty is the same effect.",
    "4.6": "The 50 MW step is within the system's 60 MW of total ramp, so ramp alone isn't the problem. At the "
    "book's ratings, congestion on lines 2-4 and 3-6 at 300 MW requires a specific mix of units, and from a "
    "cheapest-first start, the units that must rise can't get there in one interval. Look-ahead pre-positions "
    "them; the one-interval dispatch finds no feasible solution. Prices at the 300 MW interval differ by bus "
    "because of that congestion, and the ramp limit on unit 1 adds about $1.42 to the reference-bus price, "
    "on top of its $12.76 marginal cost. At rating scale 1.2 and above, the lines don't bind, the spike "
    "disappears and myopic dispatch is feasible.",
}
