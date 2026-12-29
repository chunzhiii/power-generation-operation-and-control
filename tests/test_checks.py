"""Every auto-check must pass on the reference solutions."""
import inspect
import re
from pathlib import Path

import pytest

from powerlab import check
from solutions import (m01_economic_dispatch as m1, m02_dc_network as m2, m03_dcopf_lmp as m3,
                       m04_sced as m4, m05_unit_commitment as m5, m06_scuc as m6)

CASES = [
    (check.ex_1_1, [m1.solve_ed_qp]), (check.ex_1_2, [m1.lambda_iteration]),
    (check.ex_1_3, [m1.solve_ed_segments]), (check.ex_1_4, [m1.solve_ed_tangent]),
    (check.ex_1_5, [m1.supply_curve]), (check.ex_1_6, [m1.participation_factors]),
    (check.ex_2_1, [m2.build_bbus]), (check.ex_2_2, [m2.dc_power_flow]), (check.ex_2_3, [m2.ptdf_matrix]),
    (check.ex_2_4, [m2.lodf_matrix]), (check.ex_2_5, [m2.n1_screen]), (check.ex_2_6, [m2.generator_outage_flows]),
    (check.ex_3_1, [m3.solve_dcopf_angles]), (check.ex_3_2, [m3.solve_dcopf_ptdf]), (check.ex_3_3, [m3.lmp_from_ptdf]),
    (check.ex_3_4, [m3.lmp_by_perturbation]), (check.ex_3_5, [m3.settlement]), (check.ex_3_6, [m3.solve_market]),
    (check.ex_4_1, [m4.solve_scopf]), (check.ex_4_2, [m4.scopf_iterative]), (check.ex_4_3, [m4.scopf_all_pairs]),
    (check.ex_4_4, [m4.area_import]), (check.ex_4_5, [m4.solve_scopf_soft]), (check.ex_4_6, [m4.sced_lookahead, m4.sced_myopic]),
    (check.ex_5_1, [m5.enumerate_commitments, m5.shutdown_rule]), (check.ex_5_2, [m5.priority_order]),
    (check.ex_5_3, [m5.solve_uc_tangent, m5.redispatch_cost]), (check.ex_5_4, [m5.lagrangian_relaxation]),
    (check.ex_5_5, [m5.solve_uc_4f]), (check.ex_5_6, [m5.forward_dp]), (check.ex_5_7, [m5.lp_relaxation_bound]),
    (check.ex_6_1, [m6.solve_scuc]), (check.ex_6_2, [m6.rating_sweep]), (check.ex_6_3, [m6.lazy_scuc]),
    (check.ex_6_4, [m6.solve_scuc, m6.price_schedule]), (check.ex_6_5, [m6.solve_scuc, m6.price_schedule, m6.settle]),
    (check.ex_6_6, [m6.solve_scuc]), (check.ex_6_7, [m6.solve_scuc, m6.stress_test]),
]


@pytest.mark.parametrize("fn,args", CASES, ids=[c[0].__name__ for c in CASES])
def test_reference_solution_passes(fn, args):
    assert fn(*args) is True


def _broken(*a, **k):
    return {}


@pytest.mark.parametrize("fn,args", CASES, ids=[c[0].__name__ for c in CASES])
def test_check_rejects_a_wrong_answer(fn, args):
    """A check that passes on garbage is worthless."""
    assert fn(*[_broken for _ in args]) is False


def test_stub_raises_not_implemented_reports_not_done(capsys):
    def stub(*a, **k):
        raise NotImplementedError
    assert check.ex_1_1(stub) is False
    assert "not done yet" in capsys.readouterr().out


def test_checks_do_not_import_solutions():
    src = (Path(check.__file__)).read_text()
    assert not re.search(r"^\s*(from|import)\s+solutions", src, re.M)


def test_every_answer_key_names_a_real_exercise():
    for mod, prefix in ((m1, "1."), (m2, "2."), (m3, "3."), (m4, "4."), (m5, "5."), (m6, "6.")):
        assert all(k.startswith(prefix) for k in mod.ANSWERS)


def test_solver_clears_stale_results_and_prices_fixed_binaries():
    import pyomo.environ as pyo
    from powerlab import solve
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0, 3))
    m.y = pyo.Var(within=pyo.Binary)
    m.c = pyo.Constraint(expr=m.x + m.y >= 2.5)
    m.o = pyo.Objective(expr=m.x + 1.5 * m.y)
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    assert solve(m).optimal and len(m.dual) == 0    # a free binary means no duals
    m.y.fix(0)
    assert solve(m).optimal and m.dual[m.c] == pytest.approx(1.0)
    assert m.y.is_binary()                          # the domain is restored after the solve
    m.c2 = pyo.Constraint(expr=m.x >= 4)
    res = solve(m)
    assert not res.optimal and res.status == "provenInfeasible"
    assert m.x.value is None and len(m.dual) == 0   # nothing stale left behind
