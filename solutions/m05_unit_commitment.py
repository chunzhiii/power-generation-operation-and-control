"""Module 5 reference solutions: unit commitment (Chapter 4)."""
from itertools import combinations

import numpy as np
import pyomo.environ as pyo

from powerlab import solve
from solutions.m01_economic_dispatch import lambda_iteration


def _cost(u, p):
    return u["a"] + u["b"] * p + u["c"] * p * p


def enumerate_commitments(units, load):
    """Exercise 5.1: every on/off combination; returns {on_tuple: cost or None}."""
    table = {}
    ids = sorted(units)
    for r in range(len(ids) + 1):
        for on in combinations(ids, r):
            lo = sum(units[i]["pmin"] for i in on)
            hi = sum(units[i]["pmax"] for i in on)
            if not on or not lo <= load <= hi:
                table[on] = None
            else:
                table[on] = lambda_iteration({i: units[i] for i in on}, load)["cost"]
    return table


def shutdown_rule(units, loads):
    """Exercise 5.1: cheapest combination at each load level (Example 4B)."""
    out = {}
    for load in loads:
        t = enumerate_commitments(units, load)
        out[load] = min((c, on) for on, c in t.items() if c is not None)[1]
    return out


def priority_order(units):
    """Exercise 5.2: unit ids, cheapest full-load average cost first, with those costs."""
    avg = {i: _cost(u, u["pmax"]) / u["pmax"] for i, u in units.items()}
    return sorted(avg, key=avg.get), avg


def solve_uc_tangent(units, load, n_points=41):
    """Exercise 5.3: smallest possible UC MILP with tangent-cut costs.

    The tangent at x, gated by the on/off variable u, is
        F >= (a - c x^2) u + (b + 2 c x) p
    With u = 0 this reduces to F >= 0 (since p = 0); with u = 1 it is the ordinary tangent.
    """
    T = range(len(load))
    m = pyo.ConcreteModel()
    m.u = pyo.Var(units.keys(), T, within=pyo.Binary)
    m.p = pyo.Var(units.keys(), T, bounds=(0, None))
    m.F = pyo.Var(units.keys(), T, bounds=(0, None))
    m.c = pyo.ConstraintList()
    for i, u in units.items():
        for t in T:
            m.c.add(m.p[i, t] <= u["pmax"] * m.u[i, t])
            m.c.add(m.p[i, t] >= u["pmin"] * m.u[i, t])
            for x in np.linspace(u["pmin"], u["pmax"], n_points):
                m.c.add(m.F[i, t] >= (u["a"] - u["c"] * x * x) * m.u[i, t] + (u["b"] + 2 * u["c"] * x) * m.p[i, t])
    for t in T:
        m.c.add(sum(m.p[i, t] for i in units) == load[t])
    m.cost = pyo.Objective(expr=sum(m.F[i, t] for i in units for t in T))
    res = solve(m)
    if not res.optimal:
        raise ValueError(f"UC failed: {res.status}")
    return dict(
        u={(i, t): round(m.u[i, t].value) for i in units for t in T},
        model_cost=pyo.value(m.cost),
    )


def redispatch_cost(units, load, u):
    """Exercise 5.3: true quadratic cost of a commitment, re-dispatched hour by hour."""
    total = 0.0
    for t, d in enumerate(load):
        on = {i: units[i] for i in units if u[i, t] == 1}
        total += lambda_iteration(on, d)["cost"]
    return total


def _hour_unit_response(u, lam):
    """Best response of one unit to a price (Section 4.2.2): dual contribution, u, P."""
    p = float(np.clip((lam - u["b"]) / (2 * u["c"]), u["pmin"], u["pmax"]))
    value = _cost(u, p) - lam * p
    return (value, 1, p) if value < 0 else (0.0, 0, 0.0)


def lagrangian_relaxation(units, load, iterations=10, alpha_up=0.01, alpha_down=0.002):
    """Exercise 5.4: the book's dual ascent for Example 4E.

    Returns one record per iteration. q is the dual function (a lower bound). J is the
    cost of economic-dispatching the committed units, using the book's $10,000 per hour
    penalty when the committed units cannot serve the hour.
    """
    lam = [0.0] * len(load)
    history = []
    for _ in range(iterations):
        q, J = 0.0, 0.0
        u_now, p_now, mismatch = {}, {}, []
        for t, d in enumerate(load):
            q += lam[t] * d
            total_p = 0.0
            for i, unit in units.items():
                val, on, p = _hour_unit_response(unit, lam[t])
                q += val
                u_now[i, t], p_now[i, t] = on, p
                total_p += p
            mismatch.append(d - total_p)
            on_units = {i: units[i] for i in units if u_now[i, t]}
            cap = sum(x["pmax"] for x in on_units.values())
            floor = sum(x["pmin"] for x in on_units.values())
            J += lambda_iteration(on_units, d)["cost"] if on_units and floor <= d <= cap else 10000.0
        history.append(dict(lam=list(lam), u=u_now, P=p_now, q=q, J=J, mismatch=mismatch))
        lam = [lam[t] + mismatch[t] * (alpha_up if mismatch[t] > 0 else alpha_down) for t in range(len(load))]
    return history


def _uc_core(units, load, order=None, respect_times=True, use_hot_cold=True, relax=False,
             formulation="tight", end_effect="truncate"):
    ids = sorted(units)
    T = range(len(load))
    m = pyo.ConcreteModel()
    dom = pyo.UnitInterval if relax else pyo.Binary
    m.u = pyo.Var(ids, T, within=dom)
    m.v = pyo.Var(ids, T, within=pyo.UnitInterval)  # start-up indicator
    m.w = pyo.Var(ids, T, within=pyo.UnitInterval)  # shut-down indicator
    m.p = pyo.Var(ids, T, bounds=(0, None))
    m.su = pyo.Var(ids, T, bounds=(0, None))        # start-up cost
    m.c = pyo.ConstraintList()

    def was_on(i, h):
        """Status at a pre-horizon hour h < 0, where h = -1 is the hour just before t = 0."""
        s0 = units[i]["init_status"]
        return (-h <= s0) if s0 > 0 else (-h > -s0)

    for i in ids:
        ui = units[i]
        for t in T:
            m.c.add(m.p[i, t] <= ui["pmax"] * m.u[i, t])
            m.c.add(m.p[i, t] >= ui["pmin"] * m.u[i, t])
            prev = m.u[i, t - 1] if t > 0 else int(was_on(i, -1))
            if formulation == "tight":
                m.c.add(m.u[i, t] - prev == m.v[i, t] - m.w[i, t])
            else:
                m.c.add(m.v[i, t] >= m.u[i, t] - prev)
            # Start-up cost.  Hot price applies to any start; the cold price applies if the
            # unit was off during all of the preceding t_cold hours.
            hot = ui["hot"] if use_hot_cold else ui["cold"]
            m.c.add(m.su[i, t] >= hot * m.v[i, t])
            if use_hot_cold and ui["cold"] > ui["hot"] and ui["t_cold"] > 0:
                on_recently = sum(
                    m.u[i, t - n] if t - n >= 0 else int(was_on(i, t - n)) for n in range(1, ui["t_cold"] + 1)
                )
                m.c.add(m.su[i, t] >= ui["cold"] * (m.u[i, t] - on_recently))
            if respect_times:
                up, down = ui["min_up"], ui["min_down"]
                if formulation == "tight":
                    # Rajan & Takriti (2005): turn-on / turn-off inequalities.
                    m.c.add(sum(m.v[i, s] for s in range(max(0, t - up + 1), t + 1)) <= m.u[i, t])
                    m.c.add(sum(m.w[i, s] for s in range(max(0, t - down + 1), t + 1)) <= 1 - m.u[i, t])
                else:
                    # Textbook "if it started at t it must stay on": one pair per later hour.
                    for s in range(t + 1, min(t + up, len(load))):
                        m.c.add(m.u[i, s] >= m.u[i, t] - prev)
                    for s in range(t + 1, min(t + down, len(load))):
                        m.c.add(1 - m.u[i, s] >= prev - m.u[i, t])
            # A start that could not finish its minimum up time before the horizon ends.
            if respect_times and end_effect == "strict" and t > len(load) - ui["min_up"]:
                m.c.add(m.v[i, t] == 0)
        # Hours that are already forced by the initial state.
        s0 = ui["init_status"]
        if respect_times:
            must_on = max(0, ui["min_up"] - s0) if s0 > 0 else 0
            must_off = max(0, ui["min_down"] + s0) if s0 < 0 else 0
            for t in range(min(must_on, len(load))):
                m.c.add(m.u[i, t] == 1)
            for t in range(min(must_off, len(load))):
                m.c.add(m.u[i, t] == 0)
    for t in T:
        m.c.add(sum(m.p[i, t] for i in ids) == load[t])
        if order is not None:
            for a, b in zip(order, order[1:]):
                m.c.add(m.u[a, t] >= m.u[b, t])
    m.cost = pyo.Objective(
        expr=sum(units[i]["no_load"] * m.u[i, t] + units[i]["inc"] * m.p[i, t] + m.su[i, t] for i in ids for t in T)
    )
    return m


def solve_uc_4f(units, load, case=3, formulation="tight", end_effect="truncate"):
    """Exercise 5.5: Example 4F.

    case=1: strict priority order, cold-start cost on every start, no minimum times.
    case=2: free choice, cold-start cost on every start, no minimum times.
    case=3: free choice, hot/cold start-up costs, minimum up and down times.
    end_effect applies only to case 3. "truncate" (the book's stated rules) allows a start
    near the end, with the minimum up time cut off at the horizon: $74,004.62. "strict" forbids
    a start whose minimum up time would run past the last hour: $74,109.88.
    """
    order = [3, 2, 1, 4] if case == 1 else None
    m = _uc_core(units, load, order=order, respect_times=case == 3, use_hot_cold=case == 3,
                 formulation=formulation, end_effect=end_effect)
    res = solve(m)
    if not res.optimal:
        return dict(feasible=False, status=res.status)
    return dict(
        feasible=True,
        cost=pyo.value(m.cost),
        u={k: round(m.u[k].value) for k in m.u},
        p={k: m.p[k].value for k in m.p},
    )


def forward_dp(units, load, n_keep=None, state="full"):
    """Exercise 5.6: Appendix 4B's forward DP on Example 4F, Case 3.

    state="combination" is the book's DP: a state is the on/off combination alone, and only the
    cheapest path to each combination survives. Two paths reaching the same combination with
    different times in status are treated as the same, which makes the method inexact.

    state="full" adds each unit's time in status to the state, which makes the DP exact.

    n_keep = number of states carried into the next hour (the book's N strategies), or None
    for all of them. `path` lists one on/off tuple per hour, in sorted unit order.
    """
    ids = sorted(units)
    combos = [tuple(1 if (mask >> k) & 1 else 0 for k in range(len(ids))) for mask in range(2 ** len(ids))]

    def hour_cost(state, d):
        on = [i for i, s in zip(ids, state) if s]
        if not on or not sum(units[i]["pmin"] for i in on) <= d <= sum(units[i]["pmax"] for i in on):
            return None
        rest = d - sum(units[i]["pmin"] for i in on)
        cost = sum(units[i]["no_load"] + units[i]["inc"] * units[i]["pmin"] for i in on)
        for i in sorted(on, key=lambda j: units[j]["inc"]):
            add = min(rest, units[i]["pmax"] - units[i]["pmin"])
            cost += add * units[i]["inc"]
            rest -= add
        return cost

    start_state = tuple(1 if units[i]["init_status"] > 0 else 0 for i in ids)
    start_times = tuple(units[i]["init_status"] for i in ids)
    frontier = [(0.0, start_state, start_times, [])]
    for d in load:
        best = {}
        for cost, current, times, path in frontier:
            for nxt in combos:
                hc = hour_cost(nxt, d)
                if hc is None:
                    continue
                total, new_times, ok = cost + hc, [], True
                for i, a, b, tm in zip(ids, current, nxt, times):
                    u = units[i]
                    if a == 1 and b == 0 and tm < u["min_up"]:
                        ok = False
                    if a == 0 and b == 1:
                        if -tm < u["min_down"]:
                            ok = False
                        total += u["cold"] if -tm >= u["t_cold"] else u["hot"]
                    new_times.append((tm + 1 if tm > 0 else 1) if b else (tm - 1 if tm < 0 else -1))
                if not ok:
                    continue
                key = nxt if state == "combination" else (nxt, tuple(new_times))
                if key not in best or total < best[key][0]:
                    best[key] = (total, nxt, tuple(new_times), path + [nxt])
        frontier = sorted(best.values(), key=lambda e: e[0])
        if n_keep is not None:
            frontier = frontier[:n_keep]
        if not frontier:
            return dict(feasible=False)
    cost, _, _, path = frontier[0]
    return dict(feasible=True, cost=cost, path=path)


def lp_relaxation_bound(units, load, formulation):
    """Exercise 5.7: solve the LP relaxation; a tighter model has a larger bound."""
    m = _uc_core(units, load, relax=True, formulation=formulation, end_effect="truncate")
    res = solve(m)
    if not res.optimal:
        raise ValueError(f"LP relaxation failed: {res.status}")
    return pyo.value(m.cost)


ANSWERS = {
    "5.1": "Running every available unit is not the cheapest choice: at 550 MW a single unit beats all "
    "three, because each committed unit adds fixed no-load cost and has to run at or above Pmin. "
    "The book's Table 4.2 lists unit 1 alone at 500 MW, but units 2+3 at 400/100 MW cost $4,868 against "
    "$4,912 for unit 1, so the enumeration disagrees with that one row.",
    "5.2": "The priority list ignores load level and time coupling. It is much cheaper to compute, but it "
    "doesn't reproduce the true rule of Example 4B, and the book's intermediate table prints 9.48 for unit "
    "2 where the data and its own next table give 9.401.",
    "5.3": "Equation 4.2 has the term P*U, which is bilinear. It's redundant: Equation 4.3 already forces "
    "P to 0 when U = 0, so sum(P) alone is enough and the model stays linear. Hours are independent "
    "without start-up costs, which is why simple enumeration confirms the optimum of $20,162.75.",
    "5.4": "q(lambda) is a lower bound on the optimum for every lambda, by weak duality. Any J from a feasible "
    "schedule is an upper bound. The book's closing J* = 20,017 is below the proven optimum of 20,162.75, so "
    "it can't be the cost of a feasible schedule; the J values you compute should stay at or above it. "
    "The non-zero gap and the flip-flopping commitment are the duality gap of a nonconvex problem (Appendix 4A).",
    "5.5": "The optimum under the book's stated rules is $74,004.62: unit 2 shuts down in the valley and restarts "
    "at hour 8, with its minimum up time cut off by the end of the horizon. Forbidding that gives $74,109.88. "
    "Whether the restart is right depends on load after hour 8: if load stays high, unit 2 still cycles and "
    "restarts at hour 8, but if load stays low, it runs through the valley and shuts down after hour 8. So a "
    "schedule's last hours depend on a forecast the model can't see, which is why operators solve a longer "
    "horizon than they implement or value the end state.",
    "5.6": "The book's $74,110 comes from its state being the on/off combination alone. Two paths reaching a "
    "combination with different times in status look identical, so the DP keeps the cheaper and may discard "
    "the only path that can legally continue. That's why it can miss the optimum even with every combination "
    "kept, and why N = 4 finds no feasible path. Adding time in status makes the DP exact, at the cost of many more "
    "states. A MILP needs no such choice and also returns a proven bound.",
    "5.7": "A tighter LP relaxation gives branch-and-bound a better bound before any branching. On these "
    "fleets the improvement is real but modest (about 0.1 percentage point of gap), and solve times were too "
    "noisy to rank the two formulations. Tightness pays off most on large, hard instances, not on these.",
}
