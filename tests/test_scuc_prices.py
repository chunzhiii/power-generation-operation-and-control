"""A direct test of the capstone's prices: is an LMP really a marginal cost?"""
import copy

import pyomo.environ as pyo
import pytest

from powerlab import cases as C
from solutions import m06_scuc as m6


def _cost_with_extra_load(case, sol, bus, hour, delta, monkeypatch):
    c = copy.deepcopy(case)
    c["system_load"][hour] += delta
    real = C.bus_loads

    def bumped(cs, t):
        d = dict(real(case, t))
        if t == hour:
            d[bus] += delta
        return d

    monkeypatch.setattr(m6, "bus_loads", bumped)
    cost = m6.price_schedule(c, sol, "n1")["cost"]
    monkeypatch.setattr(m6, "bus_loads", real)
    return cost


@pytest.mark.parametrize("bus,hour", [(4, 18), (6, 18), (5, 12), (4, 0)])
def test_lmp_matches_finite_difference(bus, hour, monkeypatch):
    case = C.case6_scuc()
    sol = m6.solve_scuc(case, "n1")
    lmp = m6.price_schedule(case, sol, "n1")["lmp"][bus, hour]
    d = 0.01
    up = _cost_with_extra_load(case, sol, bus, hour, d, monkeypatch)
    down = _cost_with_extra_load(case, sol, bus, hour, -d, monkeypatch)
    # Tangent costs have kinks, so the dual can lie between the one-sided slopes.
    right, left = (up - sol["cost"]) / d, (sol["cost"] - down) / d
    assert min(left, right) - 1e-4 <= lmp <= max(left, right) + 1e-4, (left, right, lmp)
