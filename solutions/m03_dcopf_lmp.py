"""Module 3 reference solutions: DC optimal power flow and LMPs (Chapter 8)."""
import numpy as np
import pyomo.environ as pyo

from powerlab import solve
from solutions.m02_dc_network import bus_index, ptdf_matrix


def _cost(u, p):
    return u["a"] + u["b"] * p + u["c"] * p * p


def solve_dcopf_angles(case, extra_load=None):
    """Exercise 3.1: B-theta form. `extra_load` is an optional {bus: MW} perturbation."""
    gens, buses, lines = case["gens"], case["buses"], case["lines"]
    load = {b: case["load"][b] + (extra_load or {}).get(b, 0.0) for b in buses}
    m = pyo.ConcreteModel()
    m.P = pyo.Var(gens.keys(), bounds=lambda m, g: (gens[g]["pmin"], gens[g]["pmax"]))
    m.theta = pyo.Var(buses)
    m.theta[case["ref"]].fix(0.0)
    flow = {l: case["base_mva"] / ln["x"] * (m.theta[ln["f"]] - m.theta[ln["t"]]) for l, ln in enumerate(lines)}

    def balance(m, b):
        out = sum(flow[l] for l, ln in enumerate(lines) if ln["f"] == b)
        into = sum(flow[l] for l, ln in enumerate(lines) if ln["t"] == b)
        return (m.P[b] if b in gens else 0.0) - out + into == load[b]

    m.balance = pyo.Constraint(buses, rule=balance)
    limited = [l for l, ln in enumerate(lines) if np.isfinite(ln["rate"])]
    m.upper = pyo.Constraint(limited, rule=lambda m, l: flow[l] <= lines[l]["rate"])
    m.lower = pyo.Constraint(limited, rule=lambda m, l: flow[l] >= -lines[l]["rate"])
    m.cost = pyo.Objective(expr=sum(_cost(gens[g], m.P[g]) for g in gens))
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    res = solve(m)
    if not res.optimal:
        raise ValueError(f"DCOPF failed: {res.status}")
    return dict(
        P={g: pyo.value(m.P[g]) for g in gens},
        theta={b: pyo.value(m.theta[b]) for b in buses},
        flow=np.array([pyo.value(flow[l]) for l in range(len(lines))]),
        lmp={b: m.dual[m.balance[b]] for b in buses},
        mu={l: m.dual[m.upper[l]] + m.dual[m.lower[l]] for l in limited},
        cost=pyo.value(m.cost),
    )


def solve_dcopf_ptdf(case):
    """Exercise 3.2: no angle variables; one system balance plus PTDF flows."""
    gens, buses, lines = case["gens"], case["buses"], case["lines"]
    idx = bus_index(case)
    H = ptdf_matrix(case)
    m = pyo.ConcreteModel()
    m.P = pyo.Var(gens.keys(), bounds=lambda m, g: (gens[g]["pmin"], gens[g]["pmax"]))
    inj = {b: (m.P[b] if b in gens else 0.0) - case["load"][b] for b in buses}
    flow = {l: sum(H[l, idx[b]] * inj[b] for b in buses) for l in range(len(lines))}
    m.balance = pyo.Constraint(expr=sum(m.P[g] for g in gens) == sum(case["load"].values()))
    limited = [l for l, ln in enumerate(lines) if np.isfinite(ln["rate"])]
    m.upper = pyo.Constraint(limited, rule=lambda m, l: flow[l] <= lines[l]["rate"])
    m.lower = pyo.Constraint(limited, rule=lambda m, l: flow[l] >= -lines[l]["rate"])
    m.cost = pyo.Objective(expr=sum(_cost(gens[g], m.P[g]) for g in gens))
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    res = solve(m)
    if not res.optimal:
        raise ValueError(f"DCOPF failed: {res.status}")
    return dict(
        P={g: pyo.value(m.P[g]) for g in gens},
        flow=np.array([pyo.value(flow[l]) for l in range(len(lines))]),
        energy=m.dual[m.balance],
        # Pyomo's dual is d(cost)/d(right-hand side), so mu <= 0 at an upper limit
        # (a bigger limit lowers cost) and mu >= 0 at a lower limit.
        mu={l: m.dual[m.upper[l]] + m.dual[m.lower[l]] for l in limited},
        cost=pyo.value(m.cost),
    )


def lmp_from_ptdf(case, energy, mu):
    """Exercise 3.3: LMP_b = energy + sum_l mu_l * PTDF(l, b), with the mu signs defined above."""
    H = ptdf_matrix(case)
    idx = bus_index(case)
    return {b: energy + sum(mu_l * H[l, idx[b]] for l, mu_l in mu.items()) for b in case["buses"]}


def lmp_by_perturbation(case, bus, delta=0.01):
    """Exercise 3.4: the definition of LMP, by central difference on the optimal cost."""
    up = solve_dcopf_angles(case, {bus: delta})["cost"]
    down = solve_dcopf_angles(case, {bus: -delta})["cost"]
    return (up - down) / (2 * delta)


def settlement(case, solution):
    """Exercise 3.5: who pays what, and where the surplus goes."""
    lmp, P, flow = solution["lmp"], solution["P"], solution["flow"]
    load_pay = sum(lmp[b] * case["load"][b] for b in case["buses"])
    gen_rev = sum(lmp[g] * P[g] for g in P)
    rent_by_line = {
        l: (lmp[ln["t"]] - lmp[ln["f"]]) * flow[l] for l, ln in enumerate(case["lines"])
    }
    return dict(load_payment=load_pay, generator_revenue=gen_rev,
                surplus=load_pay - gen_rev, congestion_rent=rent_by_line)


def solve_market(case):
    """Exercise 3.6: price-responsive load (Example 11C), maximizing social welfare."""
    gens, buses, lines = case["gens"], case["buses"], case["lines"]
    bids = case["bids"]
    idx = bus_index(case)
    H = ptdf_matrix(case)
    m = pyo.ConcreteModel()
    m.P = pyo.Var(gens.keys(), bounds=lambda m, g: (gens[g]["pmin"], gens[g]["pmax"]))
    m.D = pyo.Var(bids.keys(), bounds=lambda m, b: (0, bids[b]["worth_pmax"]))
    inj = {b: (m.P[b] if b in gens else 0.0) - (m.D[b] if b in bids else 0.0) for b in buses}
    flow = {l: sum(H[l, idx[b]] * inj[b] for b in buses) for l in range(len(lines))}
    m.balance = pyo.Constraint(expr=sum(inj[b] for b in buses) == 0)
    m.upper = pyo.Constraint(range(len(lines)), rule=lambda m, l: flow[l] <= lines[l]["rate"])
    m.lower = pyo.Constraint(range(len(lines)), rule=lambda m, l: flow[l] >= -lines[l]["rate"])
    worth = sum(bids[b]["worth_b"] * m.D[b] + bids[b]["worth_c"] * m.D[b] ** 2 for b in bids)
    m.welfare = pyo.Objective(expr=sum(_cost(gens[g], m.P[g]) for g in gens) - worth)
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    res = solve(m)
    if not res.optimal:
        raise ValueError(f"market failed: {res.status}")
    energy = m.dual[m.balance]
    mu = {l: m.dual[m.upper[l]] + m.dual[m.lower[l]] for l in range(len(lines))}
    return dict(
        P={g: pyo.value(m.P[g]) for g in gens},
        D={b: pyo.value(m.D[b]) for b in bids},
        lmp={b: energy + sum(mu[l] * H[l, idx[b]] for l in mu) for b in buses},
        flow=np.array([pyo.value(flow[l]) for l in range(len(lines))]),
    )


ANSWERS = {
    "3.1": "Without limits every LMP equals the system lambda, because in a lossless DC model a marginal MW "
    "costs the same wherever it is delivered. A binding limit makes LMPs differ. In Example 8B bus 2 gets the "
    "highest price, because more power can't reach it over the full line 1-2.",
    "3.2": "The two formulations are the same problem. The angle form is sparse, so it suits a model where many "
    "limits have to be written out. The PTDF form has dense rows but no angle variables, so it wins when few "
    "limits bind and they're added on demand, as is common in market SCUC and SCED.",
    "3.3": "An LMP is the energy price at the reference bus plus, for every binding line, the shadow price "
    "times the bus's shift factor. So the pattern of prices is entirely set by the binding constraints. "
    "Moving the reference to bus 3 changes the split: the energy piece becomes bus 3's price and every shift "
    "factor changes. The total LMP at each bus stays the same, so an energy component on its own depends on "
    "the reference choice, but price differences between buses do not.",
    "3.4": "The dual is the derivative of optimal cost with respect to load, which is the definition of an "
    "LMP. The match can fail only at a point where the derivative itself doesn't exist, such as a degenerate "
    "dispatch or a kink in a piecewise-linear cost.",
    "3.5": "Loads pay more than generators receive whenever a line is congested. The surplus equals the sum "
    "of (LMP_to - LMP_from) * flow, which is the fund Section 11.11.3 says pays holders of transmission rights. "
    "Rights let a buyer and a seller at different buses lock in their price difference. Refunding the money "
    "directly to the loads that paid it would dull the price signal and give no one that hedge.",
    "3.6": "Once load can respond to price, a congested bus sheds a little load instead of paying for more "
    "re-dispatch. Note the book's text says load is unserved at buses 4 and 5, while its own Table 11.3 "
    "shows the reductions at buses 4 and 6, which is also what you compute.",
}
