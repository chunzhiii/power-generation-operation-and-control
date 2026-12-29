"""Module 1 reference solutions: economic dispatch (Chapter 3)."""
import numpy as np
import pyomo.environ as pyo

from powerlab import solve


def _cost(u, p):
    return u["a"] + u["b"] * p + u["c"] * p * p


def solve_ed_qp(units, demand):
    """Exercise 1.1: quadratic ED; the balance dual is the system lambda."""
    m = pyo.ConcreteModel()
    m.P = pyo.Var(units.keys(), bounds=lambda m, i: (units[i]["pmin"], units[i]["pmax"]))
    m.balance = pyo.Constraint(expr=sum(m.P[i] for i in units) == demand)
    m.cost = pyo.Objective(expr=sum(_cost(units[i], m.P[i]) for i in units))
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    res = solve(m)
    if not res.optimal:
        raise ValueError(f"ED failed: {res.status}")
    return dict(P={i: pyo.value(m.P[i]) for i in units}, lam=m.dual[m.balance], cost=pyo.value(m.cost))


def dispatch_at_lambda(units, lam):
    """Exercise 1.2 helper: output of each unit at incremental cost lam (Eq. 3.6)."""
    return {i: float(np.clip((lam - u["b"]) / (2 * u["c"]), u["pmin"], u["pmax"])) for i, u in units.items()}


def lambda_iteration(units, demand, tol=1e-6):
    """Exercise 1.2: bisection on lambda, with no optimizer involved."""
    lo = min(u["b"] + 2 * u["c"] * u["pmin"] for u in units.values())
    hi = max(u["b"] + 2 * u["c"] * u["pmax"] for u in units.values())
    if not sum(u["pmin"] for u in units.values()) <= demand <= sum(u["pmax"] for u in units.values()):
        raise ValueError("demand is outside the units' combined range")
    iterations = 0
    while True:
        iterations += 1
        lam = 0.5 * (lo + hi)
        P = dispatch_at_lambda(units, lam)
        mismatch = sum(P.values()) - demand
        if abs(mismatch) <= tol or hi - lo < 1e-13:
            break
        if mismatch > 0:
            hi = lam
        else:
            lo = lam
    return dict(P=P, lam=lam, iterations=iterations, cost=sum(_cost(units[i], P[i]) for i in units))


def solve_ed_segments(units, demand, n_segments):
    """Exercise 1.3: the book's LP (Section 3.3) with equal-width chord segments."""
    m = pyo.ConcreteModel()
    keys = [(i, s) for i in units for s in range(n_segments)]
    width = {i: (units[i]["pmax"] - units[i]["pmin"]) / n_segments for i in units}
    slope = {}
    for i, s in keys:
        left = units[i]["pmin"] + s * width[i]
        slope[i, s] = (_cost(units[i], left + width[i]) - _cost(units[i], left)) / width[i]
    m.seg = pyo.Var(keys, bounds=lambda m, i, s: (0, width[i]))
    m.balance = pyo.Constraint(
        expr=sum(units[i]["pmin"] for i in units) + sum(m.seg[k] for k in keys) == demand
    )
    m.cost = pyo.Objective(
        expr=sum(_cost(units[i], units[i]["pmin"]) for i in units) + sum(slope[k] * m.seg[k] for k in keys)
    )
    res = solve(m)
    if not res.optimal:
        raise ValueError(f"LP failed: {res.status}")
    P = {i: units[i]["pmin"] + sum(pyo.value(m.seg[i, s]) for s in range(n_segments)) for i in units}
    return dict(P=P, model_cost=pyo.value(m.cost), true_cost=sum(_cost(units[i], P[i]) for i in units))


def solve_ed_tangent(units, demand, n_points):
    """Exercise 1.4: epigraph LP, with F_i >= each tangent line of the quadratic."""
    m = pyo.ConcreteModel()
    m.P = pyo.Var(units.keys(), bounds=lambda m, i: (units[i]["pmin"], units[i]["pmax"]))
    m.F = pyo.Var(units.keys())
    m.cuts = pyo.ConstraintList()
    for i, u in units.items():
        for x in np.linspace(u["pmin"], u["pmax"], n_points):
            m.cuts.add(m.F[i] >= _cost(u, x) + (u["b"] + 2 * u["c"] * x) * (m.P[i] - x))
    m.balance = pyo.Constraint(expr=sum(m.P[i] for i in units) == demand)
    m.cost = pyo.Objective(expr=sum(m.F[i] for i in units))
    res = solve(m)
    if not res.optimal:
        raise ValueError(f"LP failed: {res.status}")
    P = {i: pyo.value(m.P[i]) for i in units}
    return dict(P=P, model_cost=pyo.value(m.cost), true_cost=sum(_cost(units[i], P[i]) for i in units))


def supply_curve(units, demands):
    """Exercise 1.5: system lambda for each demand level."""
    return [solve_ed_qp(units, d)["lam"] for d in demands]


def participation_factors(units):
    """Exercise 1.6: dP_i/dP_D = (1/F_i'') / sum_j (1/F_j''), Eq. 3.8."""
    inv = {i: 1.0 / (2 * u["c"]) for i, u in units.items()}
    total = sum(inv.values())
    return {i: v / total for i, v in inv.items()}


ANSWERS = {
    "1.2": "Lambda iteration is bisection on a one-dimensional function, so it needs no solver, "
    "and it shows that lambda is the single number that coordinates all the units. The total "
    "output is monotone in lambda, and clipping at the unit limits is what produces Equation 3.6: "
    "a unit at Pmax has F' <= lambda, and a unit at Pmin has F' >= lambda.",
    "1.3": "Chords lie above a convex curve, so the LP's model_cost overestimates the true cost. "
    "Refining a grid does not guarantee a better solution: the book's 3-segment case is worse than its "
    "2-segment case, because the 3-segment breakpoints fall further from the optimum. LP solutions "
    "also sit on breakpoints, because that is where the slope changes.",
    "1.4": "Tangents lie below a convex curve, so model_cost is a lower bound on the true optimum, "
    "and tangent and chord together bracket it. That is what a MILP UC model with tangent cuts "
    "relies on: its objective can be slightly below the true cost, and re-dispatching the chosen commitment "
    "with the true quadratic cost gives the correct number.",
    "1.5": "With quadratic costs lambda is piecewise linear and continuous in demand; its slope changes "
    "when a unit hits a limit, because fewer units share further changes. With piecewise-linear costs "
    "lambda becomes a staircase, and that staircase is the supply curve of a market with stepped offers.",
    "1.6": "Participation factors are the local sensitivity of the dispatch to load. They hold only "
    "while no unit crosses a limit, which is why real-time SCED is re-solved every few minutes rather "
    "than extrapolated from the base point for long periods. For Example 3G the factors give exactly the "
    "same answer as re-solving, because no limit changes and the marginal costs are linear.",
}
