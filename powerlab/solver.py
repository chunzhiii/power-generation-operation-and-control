"""A small wrapper around HiGHS, so the exercises can focus on modelling.

`solve(model)` works for LPs, convex QPs and MILPs. It does NOT work for
mixed-integer QPs: HiGHS has no MIQP algorithm, which is why every
unit-commitment model in this course uses piecewise-linear costs.

Duals: declare `model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)` before
solving. They are only available when no integer variable is left free, so to
price a MILP you fix its binaries (see `fix_binaries`) and solve again.

`result.optimal` means optimal within `mip_gap`. A time-out is reported as
optimal=False with status "maxTimeLimit", which is not the same as infeasible.
Pyomo's sign convention is d(objective)/d(constraint right-hand side).
"""
from dataclasses import dataclass

import pyomo.environ as pyo
from pyomo.contrib.solver.common.results import SolutionStatus, TerminationCondition
from pyomo.contrib.solver.solvers.highs import Highs


@dataclass
class SolveResult:
    optimal: bool          # True if HiGHS proved optimality (within mip_gap)
    status: str            # e.g. "convergenceCriteriaSatisfied", "provenInfeasible"
    objective: float | None = None
    bound: float | None = None


def solve(model, mip_gap=1e-6, time_limit=300, tee=False):
    """Solve `model` with HiGHS and load the solution into it.

    Infeasibility does not raise an exception, because infeasible cases are part
    of the lessons here. Always look at `result.optimal`. When no solution exists,
    variable values and duals are cleared, so you can't read stale numbers by mistake.

    A fixed binary is treated as a constant, so a MILP with every binary fixed is an
    LP and has duals.
    """
    dual = getattr(model, "dual", None)
    if dual is not None:
        dual.clear()
    fixed_integers = [v for v in model.component_data_objects(pyo.Var, active=True) if v.fixed and v.is_integer()]
    domains = [(v, v.domain) for v in fixed_integers]
    for v, _ in domains:
        v.domain = pyo.Reals
    try:
        opt = Highs()
        res = opt.solve(
            model,
            tee=tee,
            time_limit=time_limit,
            rel_gap=mip_gap,
            load_solutions=False,
            raise_exception_on_nonoptimal_result=False,
        )
        optimal = res.termination_condition == TerminationCondition.convergenceCriteriaSatisfied
        if res.solution_status in (SolutionStatus.optimal, SolutionStatus.feasible):
            res.solution_loader.load_vars()
            if dual is not None and optimal and not _has_free_integers(model):
                dual.update(res.solution_loader.get_duals())
        else:
            for v in model.component_data_objects(pyo.Var, active=True):
                if not v.fixed:
                    v.value = None
    finally:
        for v, domain in domains:
            v.domain = domain
    return SolveResult(optimal, res.termination_condition.name, res.incumbent_objective, res.objective_bound)


def _has_free_integers(model):
    return any(v.is_integer() and not v.fixed for v in model.component_data_objects(pyo.Var, active=True))


def fix_binaries(model):
    """Fix every binary at its current value, rounded to 0 or 1."""
    for v in list(model.component_data_objects(pyo.Var, active=True)):
        if v.is_binary():
            v.fix(round(v.value))
