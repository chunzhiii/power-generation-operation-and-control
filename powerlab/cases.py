"""Test systems from the book (and one clearly labelled synthetic extension).

Everything is plain dictionaries and lists so you can inspect it easily.
Page numbers refer to Wood, Wollenberg & Sheble, 3rd edition (2014).
"""
from copy import deepcopy
import numpy as np


def _unit(a, b, c, pmin, pmax, **kw):
    return dict(a=a, b=b, c=c, pmin=pmin, pmax=pmax, **kw)


# ---------------------------------------------------------------- Chapter 3
def units_3a():
    """Example 3A: three units with F(P) = a + bP + cP^2 in $/h."""
    return {
        1: _unit(561.0, 7.92, 0.001562, 150.0, 600.0),
        2: _unit(310.0, 7.85, 0.00194, 100.0, 400.0),
        3: _unit(78.0, 7.97, 0.00482, 50.0, 200.0),
    }


def units_3b():
    """Example 3B: coal price falls, so unit 1 becomes much cheaper."""
    u = units_3a()
    u[1].update(a=459.0, b=6.48, c=0.00128)
    return u


# ---------------------------------------------------------------- Chapter 4
def units_4a():
    """Example 4A: heat-rate curves from the book times fuel costs 1.1/1.0/1.2."""
    return {
        1: _unit(510.0 * 1.1, 7.2 * 1.1, 0.00142 * 1.1, 150.0, 600.0),
        2: _unit(310.0, 7.85, 0.00194, 100.0, 400.0),
        3: _unit(78.0 * 1.2, 7.97 * 1.2, 0.00482 * 1.2, 50.0, 200.0),
    }


def units_4e():
    """Example 4E: three units, no start-up costs, no minimum times."""
    return {
        1: _unit(500.0, 10.0, 0.002, 100.0, 600.0),
        2: _unit(300.0, 8.0, 0.0025, 100.0, 400.0),
        3: _unit(100.0, 6.0, 0.005, 50.0, 200.0),
    }


LOAD_4E = [170.0, 520.0, 1100.0, 330.0]


def units_4f():
    """Example 4F (Table 4.5). Cost is linear: F(P) = no_load + inc * P when on.

    inc = incremental heat rate (Btu/kWh) * fuel cost ($2/MBtu) / 1000.
    init_status > 0 means on for that many hours; < 0 means off for that many.
    t_cold is the "Cold Start (h)" column of Table 4.5.
    """
    fuel = 2.0
    return {
        1: dict(pmax=80.0, pmin=25.0, inc=10.440 * fuel, no_load=213.00, min_up=4, min_down=2,
                init_status=-5, hot=150.0, cold=350.0, t_cold=4),
        2: dict(pmax=250.0, pmin=60.0, inc=9.000 * fuel, no_load=585.62, min_up=5, min_down=3,
                init_status=8, hot=170.0, cold=400.0, t_cold=5),
        3: dict(pmax=300.0, pmin=75.0, inc=8.730 * fuel, no_load=684.74, min_up=5, min_down=4,
                init_status=8, hot=500.0, cold=1100.0, t_cold=5),
        4: dict(pmax=60.0, pmin=20.0, inc=11.900 * fuel, no_load=252.00, min_up=1, min_down=1,
                init_status=-6, hot=0.0, cold=0.0, t_cold=0),
    }


LOAD_4F = [450.0, 530.0, 600.0, 540.0, 400.0, 280.0, 290.0, 500.0]


# --------------------------------------------------------- Network test cases
def case3():
    """Example 8A: the Example 3A units on the three-bus network of Figure 8.1.

    Bus loads come from the right-hand side vector printed in Example 8A.
    `rate` is the line limit in MW (infinity means unlimited).
    """
    return dict(
        name="three-bus (Ex 8A)",
        base_mva=100.0,
        ref=1,
        buses=[1, 2, 3],
        load={1: 200.0, 2: 550.0, 3: 100.0},
        gens={1: units_3a()[1], 2: units_3a()[2], 3: units_3a()[3]},
        lines=[
            dict(f=1, t=2, x=0.1, rate=np.inf),
            dict(f=1, t=3, x=0.125, rate=np.inf),
            dict(f=2, t=3, x=0.2, rate=np.inf),
        ],
    )


def case3_limited():
    """Example 8B: same system with line 1-2 limited to 150 MW."""
    c = case3()
    c["name"] = "three-bus, 1-2 limited (Ex 8B)"
    c["lines"][0]["rate"] = 150.0
    return c


_SIX_BUS_LINES = [
    (1, 2, 0.10, 0.20, 100.0), (1, 4, 0.05, 0.20, 100.0), (1, 5, 0.08, 0.30, 100.0),
    (2, 3, 0.05, 0.25, 60.0), (2, 4, 0.05, 0.10, 60.0), (2, 5, 0.10, 0.30, 60.0),
    (2, 6, 0.07, 0.20, 60.0), (3, 5, 0.12, 0.26, 60.0), (3, 6, 0.02, 0.10, 60.0),
    (4, 5, 0.20, 0.40, 60.0), (5, 6, 0.10, 0.30, 60.0),
]


def case6():
    """The six-bus system of Examples 6A, 6B, 8C and 11C.

    Each generator dict is keyed by its bus. `r` is kept for reference, but the
    DC model only uses `x`.
    """
    return dict(
        name="six-bus (Ex 6A / 8C)",
        base_mva=100.0,
        ref=1,
        buses=[1, 2, 3, 4, 5, 6],
        load={1: 0.0, 2: 0.0, 3: 0.0, 4: 100.0, 5: 100.0, 6: 100.0},
        gens={
            1: _unit(213.1, 11.669, 0.00533, 50.0, 200.0),
            2: _unit(200.0, 10.333, 0.00889, 37.5, 150.0),
            3: _unit(240.0, 10.833, 0.00741, 45.0, 180.0),
        },
        lines=[dict(f=f, t=t, r=r, x=x, rate=rate) for f, t, r, x, rate in _SIX_BUS_LINES],
    )


def case12():
    """The 12-bus system of Example 8D (Appendix 8B)."""
    lines = [
        (1, 2, 0.1, 0.2, 100), (1, 4, 0.05, 0.2, 100), (1, 5, 0.08, 0.3, 100),
        (2, 3, 0.05, 0.25, 60), (2, 4, 0.05, 0.1, 120), (2, 5, 0.1, 0.3, 60),
        (2, 6, 0.07, 0.2, 60), (3, 5, 0.12, 0.26, 60), (3, 6, 0.02, 0.1, 120),
        (4, 5, 0.2, 0.4, 60), (5, 6, 0.1, 0.3, 60),
        (7, 8, 0.1, 0.2, 100), (7, 10, 0.05, 0.2, 100), (7, 11, 0.08, 0.3, 100),
        (8, 9, 0.05, 0.25, 60), (8, 10, 0.05, 0.1, 60), (8, 11, 0.1, 0.3, 60),
        (8, 12, 0.07, 0.2, 60), (9, 11, 0.12, 0.26, 60), (9, 12, 0.02, 0.1, 120),
        (10, 11, 0.2, 0.4, 60), (11, 12, 0.1, 0.3, 60),
        (3, 9, 0.4, 0.8, 80), (5, 8, 0.4, 0.8, 80), (4, 10, 0.4, 0.8, 80),
    ]
    load = {b: 0.0 for b in range(1, 13)}
    load.update({4: 110.0, 5: 110.0, 6: 110.0, 10: 50.0, 11: 50.0, 12: 50.0})
    return dict(
        name="twelve-bus (Ex 8D / Appendix 8B)",
        base_mva=100.0,
        ref=1,
        buses=list(range(1, 13)),
        load=load,
        gens={
            1: _unit(319.65, 17.5035, 0.007995, 50.0, 200.0),
            2: _unit(300.0, 15.4995, 0.013335, 37.5, 150.0),
            3: _unit(360.0, 16.2495, 0.011115, 45.0, 180.0),
            7: _unit(213.1, 11.669, 0.00533, 50.0, 200.0),
            8: _unit(200.0, 10.333, 0.00889, 37.5, 150.0),
            9: _unit(240.0, 10.833, 0.00741, 45.0, 180.0),
        },
        lines=[dict(f=f, t=t, r=r, x=x, rate=float(rate)) for f, t, r, x, rate in lines],
    )


def case6_market():
    """Example 11C: bids and load "worth" functions on the six-bus network.

    Worth of serving P MW of the load at a bus is W(P) = worth_b*P + worth_c*P^2
    (worth_c is negative), for 0 <= P <= worth_pmax.
    """
    c = case6()
    c["name"] = "six-bus market (Ex 11C)"
    c["bids"] = {b: dict(worth_b=16.0, worth_c=-0.015, worth_pmax=100.0) for b in (4, 5, 6)}
    return c


# --------------------------------------------------- Synthetic capstone inputs
#
# NOT FROM THE BOOK. The book's six-bus data has zero start-up costs and no daily
# load curve, so a multi-hour commitment problem needs invented inputs.  These
# numbers are chosen to make the lesson visible and do not describe a real system.
LOAD_PROFILE_24H = [0.62, 0.58, 0.56, 0.55, 0.57, 0.62, 0.72, 0.83, 0.90, 0.93, 0.95, 0.96,
                    0.97, 0.97, 0.96, 0.95, 0.97, 1.00, 1.00, 0.97, 0.90, 0.82, 0.74, 0.67]


def case6_scuc(rating_scale=1.2, peak=300.0):
    """Six-bus system with a 24 h load shape, start-up costs and minimum times.

    All line ratings are multiplied by `rating_scale`. At the book's ratings the
    all-lines N-1 problem has no feasible dispatch, even with every unit on
    (you demonstrate that in Module 6).
    """
    c = case6()
    c["name"] = f"six-bus SCUC (synthetic; ratings x{rating_scale})"
    for line in c["lines"]:
        line["rate"] *= rating_scale
    extra = {1: (600.0, 4, 4), 2: (400.0, 3, 2), 3: (300.0, 3, 3)}
    for g, (su, up, down) in extra.items():
        c["gens"][g].update(startup=su, min_up=up, min_down=down)
    share = {4: 1 / 3, 5: 1 / 3, 6: 1 / 3}
    c["load_share"] = share
    c["system_load"] = [peak * s for s in LOAD_PROFILE_24H]
    c["hours"] = list(range(24))
    return c


def with_ramps(case, ramp=None):
    """Attach synthetic ramp limits (MW per interval) to a case's generators."""
    c = deepcopy(case)
    ramp = ramp or {g: 0.25 * u["pmax"] for g, u in c["gens"].items()}
    for g, r in ramp.items():
        c["gens"][g]["ramp"] = float(r)
    return c


def bus_loads(case, t):
    """{bus: MW} at hour t for a case with `system_load` and `load_share`."""
    return {b: case["system_load"][t] * s for b, s in case["load_share"].items()}


def format_schedule(case, sol):
    """Compact view: for each generator, a string of 1s and 0s, one per hour."""
    return {g: "".join(str(int(round(sol["u"][g, t]))) for t in case["hours"]) for g in case["gens"]}


def fleet_4f(copies, hours=24):
    """Synthetic: `copies` slightly different versions of the Example 4F units.

    Costs vary by a small amount per copy so that the units aren't identical. The load shape repeats Example 4F's and scales with the fleet.
    NOT FROM THE BOOK; used only to compare formulations at a larger size.
    """
    base = units_4f()
    units = {}
    for c in range(copies):
        for i, u in base.items():
            bump = 1.0 + 0.004 * c
            nu = dict(u)
            nu["inc"] = u["inc"] * bump
            nu["no_load"] = u["no_load"] * bump
            units[len(units) + 1] = nu
    load = [LOAD_4F[t % len(LOAD_4F)] * copies for t in range(hours)]
    return units, load


def f_quadratic(u, p):
    """Generator cost in $/h for a quadratic-cost unit."""
    return u["a"] + u["b"] * p + u["c"] * p * p
