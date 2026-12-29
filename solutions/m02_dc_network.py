"""Module 2 reference solutions: DC power flow, PTDF and LODF (Chapters 6-7).

Conventions used throughout the course:
  * Flow on a line is positive from `f` to `t`, in MW.
  * Injections are vectors in the order of case["buses"], in MW.
  * PTDF has shape (n_lines, n_buses); entry (l, k) is the MW flow on line l per
    MW injected at bus k and withdrawn at the reference bus.
  * LODF has shape (n_lines, n_lines); entry (l, k) is the fraction of line k's
    pre-outage flow that appears on line l after k opens. Diagonal = -1 by the
    book's definition (the outaged line's own flow goes to zero).
"""
import numpy as np


def bus_index(case):
    return {b: i for i, b in enumerate(case["buses"])}


def build_bbus(case):
    """Exercise 2.1: [Bx] in per unit, as printed in Example 8A."""
    idx = bus_index(case)
    B = np.zeros((len(idx), len(idx)))
    for line in case["lines"]:
        i, j, y = idx[line["f"]], idx[line["t"]], 1.0 / line["x"]
        B[i, i] += y
        B[j, j] += y
        B[i, j] -= y
        B[j, i] -= y
    return B


def _flow_matrix(case):
    """Flow = base_mva * Bf @ theta, one row per line."""
    idx = bus_index(case)
    Bf = np.zeros((len(case["lines"]), len(idx)))
    for l, line in enumerate(case["lines"]):
        Bf[l, idx[line["f"]]] = 1.0 / line["x"]
        Bf[l, idx[line["t"]]] = -1.0 / line["x"]
    return Bf


def dc_power_flow(case, injections):
    """Exercise 2.2: returns (theta_radians, flows_mw). Injections must sum to zero."""
    inj = np.asarray(injections, dtype=float)
    idx = bus_index(case)
    ref = idx[case["ref"]]
    keep = [i for i in range(len(idx)) if i != ref]
    B = build_bbus(case)
    theta = np.zeros(len(idx))
    theta[keep] = np.linalg.solve(B[np.ix_(keep, keep)], inj[keep] / case["base_mva"])
    flows = case["base_mva"] * _flow_matrix(case) @ theta
    return theta, flows


def ptdf_matrix(case):
    """Exercise 2.3: injection at a bus, withdrawal at the reference bus."""
    idx = bus_index(case)
    ref = idx[case["ref"]]
    keep = [i for i in range(len(idx)) if i != ref]
    X = np.zeros((len(idx), len(idx)))
    X[np.ix_(keep, keep)] = np.linalg.inv(build_bbus(case)[np.ix_(keep, keep)])
    return _flow_matrix(case) @ X


def lodf_matrix(case):
    """Exercise 2.4: LODF(l,k) = PTDF(l, f_k->t_k) / (1 - PTDF(k, f_k->t_k)).

    A line whose outage islands the network has denominator 0, and its whole
    column is set to NaN: no redistribution exists to describe.
    """
    idx = bus_index(case)
    H = ptdf_matrix(case)
    nl = len(case["lines"])
    L = np.zeros((nl, nl))
    for k, line in enumerate(case["lines"]):
        i, j = idx[line["f"]], idx[line["t"]]
        transfer = H[:, i] - H[:, j]
        denom = 1.0 - transfer[k]
        if abs(denom) < 1e-9:
            L[:, k] = np.nan
        else:
            L[:, k] = transfer / denom
            L[k, k] = -1.0
    return L


def n1_screen(case, flows, emergency_factor=1.0):
    """Exercise 2.5: all N-1 overloads, worst first, as dicts."""
    L = lodf_matrix(case)
    lines = case["lines"]
    found = []
    for k in range(len(lines)):
        if np.isnan(L[0, k]):
            continue
        post = flows + L[:, k] * flows[k]
        for l in range(len(lines)):
            limit = lines[l]["rate"] * emergency_factor
            if l != k and abs(post[l]) > limit + 1e-6:
                found.append(dict(outage=k, monitored=l, flow=float(post[l]), limit=float(limit),
                                  overload=float(abs(post[l]) - limit)))
    return sorted(found, key=lambda v: -v["overload"])


def generator_outage_flows(case, flows, gen_bus, gen_mw):
    """Exercise 2.6: lost output is picked up in proportion to the other units' Pmax."""
    idx = bus_index(case)
    H = ptdf_matrix(case)
    others = {g: u["pmax"] for g, u in case["gens"].items() if g != gen_bus}
    total = sum(others.values())
    delta = np.zeros(len(idx))
    delta[idx[gen_bus]] = -gen_mw
    for g, pmax in others.items():
        delta[idx[g]] += gen_mw * pmax / total
    return flows + H @ delta


ANSWERS = {
    "2.3": "The PTDF depends only on topology and reactances, not on the operating point. That is "
    "why it can be computed once and stored, and why it must be recomputed whenever the network switches.",
    "2.4": "The denominator 1 - PTDF(k, f_k->t_k) measures how much of a transfer takes other routes. "
    "It reaches zero when line k carries all of the transfer, which means opening k splits the network.",
    "2.5": "The screen answers 'what if' without solving a new power flow per contingency. In the DC model "
    "it matches a rebuild exactly; against AC it is only an approximation, which is why real tools "
    "confirm the worst cases with AC power flow (Section 7.6).",
    "2.6": "Which units pick up the loss matters. Reference-bus pickup and proportional pickup give different "
    "flows, so an N-1 study has to state its assumption about governor response.",
}
