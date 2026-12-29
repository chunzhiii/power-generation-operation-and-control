"""Auto-checker for the notebooks.

Expected numbers are hard-coded from the book wherever the book gives them, and
marked [reference] when they came from this course's own verified solution.
Some checks rebuild a result another way (for example, removing a line and solving
again) so they test the idea rather than one particular implementation.

Nothing here imports the solutions folder.
"""
import copy
import math
import traceback

import numpy as np

from . import cases as C

RESULTS = {}


class Report:
    def __init__(self):
        self.lines = []
        self.ok = True

    def close(self, label, got, want, tol):
        try:
            good = bool(abs(float(got) - float(want)) <= tol)
            shown = f"{float(got):.4f}"
        except (TypeError, ValueError):
            good, shown = False, repr(got)
        self._add(good, f"{label}: got {shown}, expected {want} (tolerance {tol})")

    def equal(self, label, got, want):
        self._add(got == want, f"{label}: got {got!r}, expected {want!r}")

    def true(self, label, cond, detail=""):
        self._add(bool(cond), label + (f" ({detail})" if detail else ""))

    def _add(self, good, text):
        self.ok &= good
        self.lines.append(("PASS" if good else "FAIL") + "  " + text)


def _run(ex_id, body):
    """Run one check, print results, and record pass/fail. Never raises."""
    rep = Report()
    try:
        body(rep)
    except NotImplementedError:
        RESULTS[ex_id] = False
        print(f"Exercise {ex_id}: not done yet.")
        return False
    except Exception:
        RESULTS[ex_id] = False
        print(f"Exercise {ex_id}: your code raised an error:\n")
        print(traceback.format_exc(limit=-3))
        return False
    RESULTS[ex_id] = rep.ok
    print("\n".join(rep.lines))
    print(f"\nExercise {ex_id}: " + ("ALL PASSED" if rep.ok else "some checks failed"))
    return rep.ok


def done(ex_id):
    """True once an exercise has passed. The notebooks use this to gate plots."""
    return RESULTS.get(ex_id, False)


def summary(ids):
    good = [i for i in ids if RESULTS.get(i)]
    print(f"{len(good)} of {len(ids)} exercises passing.")
    missing = [i for i in ids if not RESULTS.get(i)]
    if missing:
        print("Still to do: " + ", ".join(missing))
    return not missing


def _line(case, f, t):
    for l, ln in enumerate(case["lines"]):
        if ln["f"] == f and ln["t"] == t:
            return l
    raise KeyError((f, t))


def _unlimited(case):
    for ln in case["lines"]:
        ln["rate"] = np.inf
    return case


def _f(u, p):
    return u["a"] + u["b"] * p + u["c"] * p * p


def _flip(case):
    """The same physical network with each line's from and to buses swapped.

    Every binding limit in the book's data runs from f to t. Reversing the lines makes the
    same limits bind in the negative direction, which catches a forgotten lower limit.
    """
    c = copy.deepcopy(case)
    for ln in c["lines"]:
        ln["f"], ln["t"] = ln["t"], ln["f"]
    return c


def _with_rate(case, f, t, rate):
    c = copy.deepcopy(case)
    c["lines"][_line(c, f, t)]["rate"] = rate
    return c


def _need(sol, tag):
    if sol.get("feasible") is False:
        raise ValueError(f"{tag}: your model came back infeasible, status {sol.get('status')}")
    return sol


# ---------------- independent numerical helpers (not the exercise solutions) ----
def _dc_flows(case, inj, skip=None):
    """Flows from a fresh sparse-free DC solve, optionally with line `skip` removed."""
    idx = {b: i for i, b in enumerate(case["buses"])}
    lines = [ln for l, ln in enumerate(case["lines"]) if l != skip]
    n = len(idx)
    A = np.zeros((len(lines), n))
    for r, ln in enumerate(lines):
        A[r, idx[ln["f"]]] = 1 / ln["x"]
        A[r, idx[ln["t"]]] = -1 / ln["x"]
    inc = np.zeros((len(lines), n))
    for r, ln in enumerate(lines):
        inc[r, idx[ln["f"]]], inc[r, idx[ln["t"]]] = 1, -1
    B = inc.T @ A
    keep = [i for b, i in idx.items() if b != case["ref"]]
    th = np.zeros(n)
    th[keep] = np.linalg.solve(B[np.ix_(keep, keep)], np.asarray(inj, float)[keep])
    flows = A @ th
    if skip is None:
        return flows
    return np.insert(flows, skip, 0.0)


def _inj6():
    return [200.0, 50.0, 50.0, -100.0, -100.0, -100.0]


def _lambda_of(units, demand):
    lo, hi = 0.0, 100.0
    for _ in range(200):
        lam = 0.5 * (lo + hi)
        tot = sum(np.clip((lam - u["b"]) / (2 * u["c"]), u["pmin"], u["pmax"]) for u in units.values())
        lo, hi = (lam, hi) if tot < demand else (lo, lam)
    return lam


# ------------------------------------------------------------------- Module 1
def ex_1_1(fn):
    def body(r):
        a = fn(C.units_3a(), 850.0)
        for i, want in zip((1, 2, 3), (393.2, 334.6, 122.2)):
            r.close(f"Ex 3A P{i}", a["P"][i], want, 0.1)
        r.close("Ex 3A lambda", a["lam"], 9.148, 0.001)
        r.close("Ex 3A cost (Ex 3C table)", a["cost"], 8194.356, 0.01)
        b = fn(C.units_3b(), 850.0)
        for i, want in zip((1, 2, 3), (600.0, 187.1, 62.9)):
            r.close(f"Ex 3B P{i}", b["P"][i], want, 0.1)
        r.close("Ex 3B lambda", b["lam"], 8.576, 0.001)
    return _run("1.1", body)


def ex_1_2(fn):
    def body(r):
        a = fn(C.units_3a(), 850.0)
        r.close("Ex 3A lambda", a["lam"], 9.148, 0.001)
        r.close("Ex 3A P1", a["P"][1], 393.2, 0.1)
        b = fn(C.units_3b(), 850.0)
        r.close("Ex 3B P1 at its limit", b["P"][1], 600.0, 1e-6)
        r.close("Ex 3B P2", b["P"][2], 187.1, 0.1)
        r.close("Ex 3B lambda", b["lam"], 8.576, 0.001)
        r.true("Ex 3B power balance", abs(sum(b["P"].values()) - 850.0) < 1e-3)
        r.true("Reports a positive iteration count", b["iterations"] > 0)
    return _run("1.2", body)


def ex_1_3(fn):
    def body(r):
        table = {1: 8227.870, 2: 8195.369, 3: 8204.105, 5: 8195.206, 10: 8194.554, 50: 8194.357}
        for n, want in table.items():
            s = fn(C.units_3a(), 850.0, n)
            r.close(f"{n:>2} segments: true cost (Ex 3C table)", s["true_cost"], want, 0.01)
            r.true(f"{n:>2} segments: chord model_cost >= true_cost", s["model_cost"] >= s["true_cost"] - 1e-6)
        s = fn(C.units_3a(), 850.0, 5)
        for i, want in zip((1, 2, 3), (400.0, 340.0, 110.0)):
            r.close(f"5 segments P{i} (Ex 3C table)", s["P"][i], want, 0.01)
    return _run("1.3", body)


def ex_1_4(fn):
    def body(r):
        true_opt = 8194.356
        last = -math.inf
        for n in (5, 21, 201):
            s = fn(C.units_3a(), 850.0, n)
            r.true(f"{n} points: model_cost <= true optimum <= true_cost",
                   s["model_cost"] <= true_opt + 1e-3 and s["true_cost"] >= true_opt - 1e-3,
                   f"model {s['model_cost']:.3f}, true {s['true_cost']:.3f}")
            r.true(f"{n} points: bound improves", s["model_cost"] >= last - 1e-6)
            last = s["model_cost"]
        s = fn(C.units_3a(), 850.0, 201)
        r.close("201 points: P1 near the exact 393.2", s["P"][1], 393.2, 1.0)
        r.close("201 points: model cost close to the true optimum", s["model_cost"], true_opt, 0.05)
    return _run("1.4", body)


def ex_1_5(fn):
    def body(r):
        ds = [400.0, 850.0, 1000.0, 1150.0]
        lams = fn(C.units_3a(), ds)
        r.equal("One lambda per demand", len(lams), len(ds))
        for d, got in zip(ds, lams):
            r.close(f"lambda at {d:.0f} MW", got, round(_lambda_of(C.units_3a(), d), 4), 0.002)
    return _run("1.5", body)


def ex_1_6(fn):
    def body(r):
        pf = fn(C.units_3a())
        for i, want in zip((1, 2, 3), (0.47, 0.38, 0.15)):
            r.close(f"Ex 3G factor {i}", pf[i], want, 0.005)
        r.close("Factors sum to 1", sum(pf.values()), 1.0, 1e-9)
    return _run("1.6", body)


# ------------------------------------------------------------------- Module 2
def _inj_3bus():
    return [393.1698 - 200.0, 334.6083 - 550.0, 122.2264 - 100.0]


def ex_2_1(fn):
    def body(r):
        B = np.asarray(fn(C.case3()))
        r.true("Three-bus [Bx] matches Example 8A",
               np.allclose(B, [[18, -10, -8], [-10, 15, -5], [-8, -5, 13]]))
        B6 = np.asarray(fn(C.case6()))
        r.true("Six-bus: symmetric", np.allclose(B6, B6.T))
        r.true("Six-bus: rows sum to zero", np.allclose(B6.sum(axis=1), 0))
        r.close("Six-bus: B[1,1] = 1/0.2 + 1/0.2 + 1/0.3", B6[0, 0], 13.3333, 1e-3)
    return _run("2.1", body)


def ex_2_2(fn):
    def body(r):
        th, f = fn(C.case3(), _inj_3bus())
        for lab, got, want in zip(("1-2", "1-3", "2-3"), f, (158.1776, 34.9922, -57.2186)):
            r.close(f"Ex 8A flow {lab}", got, want, 0.01)
        r.close("Ex 8A theta2 (rad)", th[1], -0.1582, 1e-3)
        r.close("Ex 8A theta3 (rad)", th[2], -0.0437, 1e-3)
        _, f6 = fn(C.case6(), _inj6())
        want = (60.65, 76.66, 62.69, 13.68, 32.03, 22.26, 42.67, 12.54, 51.14, 8.69, 6.18)
        for ln, got, w in zip(C.case6()["lines"], f6, want):
            r.close(f"Figure 6.23 flow {ln['f']}-{ln['t']}", got, w, 0.01)
        c3 = C.case6()
        c3["ref"] = 3
        r.true("Moving the reference to bus 3 leaves flows unchanged",
               np.allclose(fn(c3, _inj6())[1], f6, atol=1e-8))
    return _run("2.2", body)


def ex_2_3(fn):
    def body(r):
        c = C.case6()
        H = np.asarray(fn(c))
        r.equal("Shape", H.shape, (11, 6))
        r.true("Reference-bus column is zero", np.allclose(H[:, 0], 0))
        r.close("PTDF(1->3, line 1-4) from Example 7A", H[1, 0] - H[1, 2], 0.2949, 1e-3)
        r.true("PTDF * injections reproduces Figure 6.23 flows",
               np.allclose(H @ np.array(_inj6()), _dc_flows(c, _inj6()), atol=1e-8))
        c3 = C.case6()
        c3["ref"] = 3
        H3 = np.asarray(fn(c3))
        r.true("With the reference at bus 3, bus 3's column is zero", np.allclose(H3[:, 2], 0))
        r.true("With the reference at bus 3, flows are unchanged",
               np.allclose(H3 @ np.array(_inj6()), _dc_flows(c, _inj6()), atol=1e-8))
    return _run("2.3", body)


def ex_2_4(fn):
    def body(r):
        c = C.case6()
        L = np.asarray(fn(c))
        r.close("LODF(3-5 | 3-6) from Example 7A", L[_line(c, 3, 5), _line(c, 3, 6)], 0.4747, 1e-3)
        r.true("Diagonal is -1", np.allclose(np.diag(L), -1))
        base = _dc_flows(c, _inj6())
        worst = 0.0
        for k in range(11):
            rebuilt = _dc_flows(c, _inj6(), skip=k)
            worst = max(worst, np.abs(base + L[:, k] * base[k] - rebuilt).max())
        r.true("Matches removing each line and re-solving", worst < 1e-7, f"worst error {worst:.1e} MW")
        radial = dict(buses=[1, 2, 3], ref=1, base_mva=100.0,
                      lines=[dict(f=1, t=2, x=0.1, rate=1.0), dict(f=2, t=3, x=0.1, rate=1.0)], gens={}, load={})
        Lr = np.asarray(fn(radial), dtype=float)
        r.true("Islanding outage: its column is NaN, no crash", np.isnan(Lr[:, 0]).all())
    return _run("2.4", body)


def ex_2_5(fn):
    def body(r):
        c = C.case6()
        base = _dc_flows(c, _inj6())
        expected = []
        for k in range(11):
            post = _dc_flows(c, _inj6(), skip=k)
            for l in range(11):
                if l != k and abs(post[l]) > c["lines"][l]["rate"] + 1e-6:
                    expected.append((abs(post[l]) - c["lines"][l]["rate"], k, l))
        expected.sort(reverse=True)
        v = fn(c, base)
        r.equal("Number of overloads", len(v), len(expected))
        r.equal("Worst: outage 1-4, overload on 2-4", (v[0]["outage"], v[0]["monitored"]), (1, 4))
        r.close("Worst post-outage flow [reference]", v[0]["flow"], 90.65, 0.01)
        r.close("Worst overload is in MW [reference]", v[0]["overload"], 30.65, 0.01)
        r.true("Sorted worst first", all(v[i]["overload"] >= v[i + 1]["overload"] for i in range(len(v) - 1)))
        v2 = fn(c, base, emergency_factor=1.25)
        r.true("A larger emergency limit gives fewer overloads", len(v2) < len(v))
        r.close("The limit field includes the emergency factor", v2[0]["limit"], 1.25 * c["lines"][v2[0]["monitored"]]["rate"], 1e-9)
        vf = fn(_flip(c), -base)
        r.equal("Lines reversed: same number of overloads", len(vf), len(expected))
        r.close("Lines reversed: flow keeps its sign", vf[0]["flow"], -90.65, 0.01)
    return _run("2.5", body)


def ex_2_6(fn):
    def body(r):
        c = C.case6()
        base = _dc_flows(c, _inj6())
        got = np.asarray(fn(c, base, 2, 50.0))
        # Unit 2 (50 MW) trips; units 1 and 3 pick up in proportion to 200 : 180.
        inj = np.array(_inj6())
        inj[1] -= 50.0
        inj[0] += 50.0 * 200 / 380
        inj[2] += 50.0 * 180 / 380
        r.true("Matches a fresh DC solve with the new injections",
               np.allclose(got, _dc_flows(c, inj), atol=1e-6))
    return _run("2.6", body)


# ------------------------------------------------------------------- Module 3
def _check_8c_limits(r, s):
    for g, want in zip((1, 2, 3), (102.34, 122.18, 75.48)):
        r.close(f"Ex 8C P{g}", s["P"][g], want, 0.01)
    r.close("Ex 8C cost", s["cost"], 4158.2, 0.1)


def ex_3_1(fn):
    def body(r):
        a = fn(C.case3())
        for g, want in zip((1, 2, 3), (393.1698, 334.6083, 122.2264)):
            r.close(f"Ex 8A P{g}", a["P"][g], want, 0.01)
        for b in (1, 2, 3):
            r.close(f"Ex 8A LMP bus {b}", a["lmp"][b], 9.1483, 1e-3)
        b_ = fn(C.case3_limited())
        for g, want in zip((1, 2, 3), (382.7244, 345.4528, 121.8228)):
            r.close(f"Ex 8B P{g}", b_["P"][g], want, 0.01)
        for b, want in zip((1, 2, 3), (9.1156, 9.1904, 9.1444)):
            r.close(f"Ex 8B LMP bus {b}", b_["lmp"][b], want, 1e-3)
        r.close("Ex 8B flow 1-2 at its limit", b_["flow"][0], 150.0, 1e-3)
        r.true("Ex 8B shadow price is negative at an upper limit", b_["mu"][0] < -0.01, f"{b_['mu'][0]:.4f}")
        fb = fn(_flip(C.case3_limited()))
        r.close("Ex 8B, lines reversed: P1 unchanged", fb["P"][1], 382.7244, 0.01)
        r.close("Ex 8B, lines reversed: flow is -150", fb["flow"][0], -150.0, 1e-3)
        r.true("Ex 8B, lines reversed: shadow price is positive at a lower limit", fb["mu"][0] > 0.01)
        bumped = C.case3()
        bumped["load"][3] += 10.0
        r.close("extra_load does the same as a larger load",
                fn(C.case3(), {3: 10.0})["cost"], fn(bumped)["cost"], 1e-3)
        c = fn(C.case6())
        _check_8c_limits(r, c)
        for b, want in zip(range(1, 7), (12.760, 12.505, 11.952, 13.089, 12.648, 13.149)):
            r.close(f"Ex 8C LMP bus {b}", c["lmp"][b], want, 2e-3)
        cf = fn(_flip(C.case6()))
        _check_8c_limits(r, cf)
        un = fn(_unlimited(C.case6()))
        r.close("Ex 8C without limits: cost", un["cost"], 4145.2, 0.1)
        r.close("Ex 8C without limits: lambda", un["lmp"][4], 12.443, 2e-3)
    return _run("3.1", body)


def ex_3_2(fn):
    def body(r):
        s = fn(C.case6())
        _check_8c_limits(r, s)
        c = C.case6()
        r.close("Shadow price on 2-4 (magnitude)", abs(s["mu"][_line(c, 2, 4)]), 0.860, 0.002)
        r.close("Shadow price on 3-6 (magnitude)", abs(s["mu"][_line(c, 3, 6)]), 1.690, 0.004)
        r.close("Flow on 2-4 at limit", s["flow"][_line(c, 2, 4)], 60.0, 1e-3)
        r.true("Shadow prices are negative at upper limits", s["mu"][_line(c, 2, 4)] < 0 and s["mu"][_line(c, 3, 6)] < 0)
        r.close("Energy price = bus 1 LMP in Ex 8C", s["energy"], 12.760, 2e-3)
        f = fn(_flip(c))
        _check_8c_limits(r, f)
        r.true("Lines reversed: shadow prices are positive", f["mu"][_line(_flip(c), 4, 2)] > 0)
    return _run("3.2", body)


def ex_3_3(fn):
    def body(r):
        c = C.case6()
        # Example 8C: energy price = LMP at the reference bus. The book rounds these shadow prices
        # to 0.860 and 1.690, so the unrounded [reference] values keep the rebuilt LMPs within tolerance.
        mu = {l: 0.0 for l in range(11)}
        mu[_line(c, 2, 4)] = -0.8592
        mu[_line(c, 3, 6)] = -1.6873
        lmp = fn(c, 12.760, mu)
        for b, want in zip(range(1, 7), (12.760, 12.505, 11.952, 13.089, 12.648, 13.149)):
            r.close(f"Rebuilt LMP bus {b}", lmp[b], want, 3e-3)
    return _run("3.3", body)


def ex_3_4(fn):
    def body(r):
        for b, want in zip((4, 5, 6), (13.089, 12.648, 13.149)):
            r.close(f"Ex 8C LMP bus {b}, by finite difference", fn(C.case6(), b), want, 3e-3)
    return _run("3.4", body)


def ex_3_5(fn):
    def body(r):
        c = C.case6()
        lmp = dict(zip(range(1, 7), (12.760, 12.505, 11.952, 13.089, 12.648, 13.149)))
        P = {1: 102.34, 2: 122.18, 3: 75.48}
        flow = np.array(_dc_flows(c, [102.34, 122.18, 75.48, -100.0, -100.0, -100.0]))
        s = fn(c, dict(lmp=lmp, P=P, flow=flow))
        r.close("Load payment", s["load_payment"], 100 * (13.089 + 12.648 + 13.149), 0.01)
        r.close("Generator revenue", s["generator_revenue"],
                12.760 * 102.34 + 12.505 * 122.18 + 11.952 * 75.48, 0.01)
        r.close("Surplus equals limits x shadow prices", s["surplus"], (0.860 + 1.690) * 60.0, 0.5)
        r.close("Surplus equals total congestion rent", sum(s["congestion_rent"].values()), s["surplus"], 0.05)
    return _run("3.5", body)


def ex_3_6(fn):
    def body(r):
        s = fn(C.case6_market())
        for g, want in zip((1, 2, 3), (98.6, 120.7, 77.4)):
            r.close(f"Table 11.3 generator {g}", s["P"][g], want, 0.06)
        for b, want in zip((4, 5, 6), (98.9, 100.0, 97.9)):
            r.close(f"Table 11.3 load {b}", s["D"][b], want, 0.06)
        for b, want in zip(range(1, 7), (12.72, 12.48, 11.98, 13.03, 12.62, 13.06)):
            r.close(f"Table 11.3 LMP bus {b}", s["lmp"][b], want, 0.006)
        f = fn(_flip(C.case6_market()))
        r.close("Lines reversed: load at bus 4 unchanged", f["D"][4], 98.9, 0.06)
        r.close("Lines reversed: LMP at bus 6 unchanged", f["lmp"][6], 13.06, 0.006)
    return _run("3.6", body)


# ------------------------------------------------------------------- Module 4
def _pair(c, mon, out):
    return (_line(c, *mon), _line(c, *out))


_8D_FINAL_P = {1: 50.00, 2: 83.82, 3: 45.00, 7: 92.96, 8: 43.08, 9: 165.14}
_8D_FINAL_LMP = {1: 17.926, 2: 17.735, 3: 17.195, 4: 18.470, 5: 17.395, 6: 18.309,
                 7: 12.660, 8: 11.099, 9: 13.280, 10: 28.681, 11: 15.007, 12: 12.999}


def ex_4_1(fn):
    def body(r):
        c = C.case12()
        base = fn(c)
        for g, want in zip((1, 2, 3, 7, 8, 9), (50.0, 37.5, 45.0, 93.13, 130.98, 123.40)):
            r.close(f"Ex 8D base P at bus {g}", base["P"][g], want, 0.01)
        r.close("Ex 8D base lambda at bus 10", base["lmp"][10], 12.662, 1e-3)
        pairs = [_pair(c, (8, 10), (7, 10)), _pair(c, (2, 6), (3, 6))]
        sec = _need(fn(c, pairs), "secure case")
        for g, want in _8D_FINAL_P.items():
            r.close(f"Ex 8D secure P at bus {g}", sec["P"][g], want, 0.01)
        for b, want in _8D_FINAL_LMP.items():
            r.close(f"Ex 8D secure LMP bus {b}", sec["lmp"][b], want, 2e-3)
        r.close("Shadow price, 8-10 for loss of 7-10 (magnitude)", abs(sec["mu_c"][pairs[0]]), 22.27, 0.01)
        r.close("Shadow price, 2-6 for loss of 3-6 (magnitude)", abs(sec["mu_c"][pairs[1]]), 1.58, 0.01)
        fc = _flip(c)
        fpairs = [_pair(fc, (10, 8), (10, 7)), _pair(fc, (6, 2), (6, 3))]
        fsec = _need(fn(fc, fpairs), "lines reversed")
        r.close("Lines reversed: same secure P at bus 9", fsec["P"][9], 165.14, 0.01)
        tight = _with_rate(c, 1, 2, 4.1)
        ts = _need(fn(tight, pairs), "line 1-2 tightened")
        r.true("Base limits still apply alongside contingencies", abs(ts["flow"][0]) <= 4.1 + 1e-5,
               f"|flow on 1-2| = {abs(ts['flow'][0]):.3f} with a 4.1 MW limit")
        tf = _need(fn(_flip(tight), fpairs), "line 1-2 tightened, reversed")
        r.true("...and in the reverse direction", abs(tf["flow"][0]) <= 4.1 + 1e-5)
    return _run("4.1", body)


def ex_4_2(fn):
    def body(r):
        c = C.case12()
        res = fn(c)
        h = res["history"]
        r.equal("Contingencies added", len(h), 2)
        r.equal("First: drop 7-10, overload on 8-10", (h[0]["outage"], h[0]["monitored"]),
                (_line(c, 7, 10), _line(c, 8, 10)))
        r.close("First contingency flow", abs(h[0]["flow"]), 93.22, 0.01)
        r.equal("Second: drop 3-6, overload on 2-6", (h[1]["outage"], h[1]["monitored"]),
                (_line(c, 3, 6), _line(c, 2, 6)))
        r.close("Second contingency flow", abs(h[1]["flow"]), 75.06, 0.01)
        r.true("Converged", res["converged"])
        r.equal("Running out of iterations is not convergence", fn(c, max_iter=1)["converged"], False)
        for b, want in _8D_FINAL_LMP.items():
            r.close(f"Final LMP bus {b}", res["solution"]["lmp"][b], want, 2e-3)
    return _run("4.2", body)


def ex_4_3(fn):
    def body(r):
        sol, n = fn(C.case12())
        r.equal("Monitored/outaged pairs written out (25 x 24)", n, 600)
        r.close("Same cost as the search [reference]", sol["cost"], 8257.99, 0.05)
        for g, want in _8D_FINAL_P.items():
            r.close(f"Same dispatch at bus {g}", sol["P"][g], want, 0.02)
    return _run("4.3", body)


def ex_4_4(fn):
    def body(r):
        c = C.case12()
        area1 = {1, 2, 3, 4, 5, 6}
        inj = [0.0] * 12
        P = {1: 50, 2: 37.5, 3: 45, 7: 93.13, 8: 130.98, 9: 123.40}
        for b in c["buses"]:
            inj[b - 1] = P.get(b, 0.0) - c["load"][b]
        r.close("Ex 8D base import to area 1 (book prints 197.6 from rounded ties)",
                fn(c, _dc_flows(c, inj), area1), 197.5, 0.2)
        P = _8D_FINAL_P
        for b in c["buses"]:
            inj[b - 1] = P.get(b, 0.0) - c["load"][b]
        r.close("Ex 8D secure import to area 1", fn(c, _dc_flows(c, inj), area1), 151.2, 0.2)
    return _run("4.4", body)


def ex_4_5(fn):
    def body(r):
        c = C.case6()
        hi = fn(c, penalty=1000.0)
        lo = fn(c, penalty=100.0)
        r.true("Six-bus has violations left to price", hi["violation_mw"] > 1.0)
        r.close("Power balance", sum(hi["P"].values()), 300.0, 1e-6)
        r.close("Largest violation [reference]", hi["worst_violation"], 16.05, 0.02)
        r.equal("On line 2-4, for loss of 1-4", hi["worst_pair"], _pair(c, (2, 4), (1, 4)))
        r.close("Dispatch unchanged by penalty size", hi["P"][1], lo["P"][1], 0.01)
        r.close("Bus 4 LMP scales with the penalty [reference]", hi["lmp"][4], 870.1, 0.5)
        r.close("Bus 4 LMP at the lower penalty [reference]", lo["lmp"][4], 97.2, 0.5)
        f = fn(_flip(c), penalty=1000.0)
        r.close("Lines reversed: same largest violation", f["worst_violation"], 16.05, 0.02)
        # Base-case slack: shrink all ratings, and make emergency limits too loose to bind.
        small = copy.deepcopy(c)
        for ln in small["lines"]:
            ln["rate"] *= 0.1
        sb = fn(small, emergency_factor=1000.0, penalty=1000.0)
        inj = [sb["P"].get(b, 0.0) - small["load"][b] for b in small["buses"]]
        over = sum(max(0.0, abs(x) - ln["rate"]) for x, ln in zip(_dc_flows(small, inj), small["lines"]))
        r.true("Tight base limits are violated in this test", over > 1.0, f"{over:.1f} MW")
        r.close("violation_mw counts base-case slack", sb["violation_mw"], over, 1e-3)
    return _run("4.5", body)


def ex_4_6(look, myopic):
    def body(r):
        c = C.with_ramps(C.case6_scuc(rating_scale=1.0), {1: 20.0, 2: 20.0, 3: 20.0})
        loads = [180.0, 200.0, 250.0, 300.0, 300.0]
        la = look(c, loads)
        r.true("Look-ahead is feasible", la["feasible"])
        r.close("Look-ahead total cost [reference]", la["cost"], 17483.63, 0.5)
        for g in c["gens"]:
            steps = [abs(la["P"][g, t + 1] - la["P"][g, t]) for t in range(4)]
            r.true(f"Unit {g} respects its ramp", max(steps) <= 20.0 + 1e-6)
        r.close("300 MW interval, reference-bus price [reference]", la["energy_price"][3], 14.18, 0.01)
        for b, want in zip(c["buses"], (14.18, 12.99, 11.95, 15.67, 13.73, 14.61)):
            r.close(f"300 MW interval, LMP bus {b} [reference]", la["lmp"][b, 3], want, 0.01)
        fall = look(c, list(reversed(loads)))
        for g in c["gens"]:
            steps = [fall["P"][g, t] - fall["P"][g, t + 1] for t in range(4)]
            r.true(f"Falling load: unit {g} respects its ramp-down", max(steps) <= 20.0 + 1e-6)
        p0 = {1: 60.0, 2: 90.0, 3: 60.0}
        for tag, res in (("look-ahead", look(c, [250.0], p0)), ("one-at-a-time", myopic(c, [250.0], p0))):
            r.true(f"{tag}: p0 limits the first interval",
                   res["feasible"] and all(abs(res["P"][g, 0] - p0[g]) <= 20.0 + 1e-6 for g in p0))
        high = {1: 100.0, 2: 100.0, 3: 100.0}
        r.true("look-ahead: p0 limits ramp-down too", not look(c, [180.0], high)["feasible"] or
               all(high[g] - look(c, [180.0], high)["P"][g, 0] <= 20.0 + 1e-6 for g in high))
        my = myopic(c, loads)
        r.true("One-at-a-time dispatch fails", not my["feasible"])
        r.equal("It fails at the interval of 300 MW", my["failed_at"], 3)
    return _run("4.6", body)


# ------------------------------------------------------------------- Module 5
def ex_5_1(enum, rule):
    def body(r):
        t = enum(C.units_4a(), 550.0)
        book = {(1,): 5389, (2, 3): 5418, (1, 3): 5497, (1, 2): 5471, (1, 2, 3): 5617}
        for on, want in book.items():
            r.close(f"Table 4.1, units {on} (book rounds each unit)", t[on], want, 2.0)
        for on in ((), (2,), (3,)):
            r.true(f"Table 4.1, units {on} infeasible", t[on] is None)
        low = enum(C.units_4a(), 200.0)
        r.true("At 200 MW, all three units are infeasible: their minimums total 300 MW", low[(1, 2, 3)] is None)
        rows = rule(C.units_4a(), list(range(1200, 450, -50)))
        for load in range(1200, 1000, -50):
            r.equal(f"Table 4.2 at {load} MW", tuple(rows[load]), (1, 2, 3))
        for load in range(1000, 600, -50):
            r.equal(f"Table 4.2 at {load} MW", tuple(rows[load]), (1, 2))
        for load in (600, 550):
            r.equal(f"Table 4.2 at {load} MW", tuple(rows[load]), (1,))
        r.equal("500 MW: differs from the book's table (see the note)", tuple(rows[500]), (2, 3))
    return _run("5.1", body)


def ex_5_2(fn):
    def body(r):
        order, avg = fn(C.units_4a())
        r.equal("Example 4D order", list(order), [2, 1, 3])
        for i, want in zip((1, 2, 3), (9.79, 9.401, 11.188)):
            r.close(f"Full-load average cost, unit {i}", avg[i], want, 0.005)
    return _run("5.2", body)


_OPT_4E = 20162.75


def ex_5_3(solve_fn, redispatch):
    def body(r):
        s = solve_fn(C.units_4e(), C.LOAD_4E)
        want = {0: (0, 0, 1), 1: (0, 1, 1), 2: (1, 1, 1), 3: (0, 1, 1)}
        for t, row in want.items():
            r.equal(f"Hour {t + 1} commitment", tuple(int(round(s["u"][i, t])) for i in (1, 2, 3)), row)
        r.true("Tangent model_cost is a lower bound", s["model_cost"] <= _OPT_4E + 1e-3,
               f"{s['model_cost']:.2f}")
        r.close("Model cost within $1 of the true cost", s["model_cost"], _OPT_4E, 1.0)
        # If Pmin is ignored, the cheap unit 3 would run below its 180 MW minimum here.
        v = C.units_4e()
        v[3]["pmin"] = 180.0
        low = solve_fn(v, [150.0])
        r.equal("A unit can't run below its Pmin, so unit 3 stays off at 150 MW", int(round(low["u"][3, 0])), 0)
        r.close("True cost after re-dispatch [reference: found by enumeration]",
                redispatch(C.units_4e(), C.LOAD_4E, s["u"]), _OPT_4E, 0.01)
    return _run("5.3", body)


def ex_5_4(fn):
    def body(r):
        h = fn(C.units_4e(), C.LOAD_4E, iterations=10)
        r.equal("One record per iteration", len(h), 10)
        book_lam = {2: (1.7, 5.2, 11.0, 3.3), 3: (3.4, 10.4, 16.0, 6.6), 4: (5.1, 10.24, 15.8, 9.9),
                    6: (8.5, 9.92, 15.4, 10.7)}
        for it, lam in book_lam.items():
            for t, want in enumerate(lam):
                r.close(f"Iteration {it}, lambda hour {t + 1}", h[it - 1]["lam"][t], want, 0.01)
        book_q = {2: 14982, 3: 18344, 4: 19214, 5: 19532, 6: 19442, 10: 19485}
        for it, want in book_q.items():
            r.close(f"Iteration {it}, q", h[it - 1]["q"], want, 1.0)
        r.true("Every q is a lower bound on the optimum", all(x["q"] <= _OPT_4E + 1e-6 for x in h))
        r.true("No J is below the optimum, unlike the book's closing 20,017",
               all(x["J"] >= _OPT_4E - 0.01 for x in h))
        r.close("Iteration 6, J [reference: book prints 20,170]", h[5]["J"], _OPT_4E, 0.01)
    return _run("5.4", body)


def _walk_4f(sol_u, U=None, L=None):
    """Independent cost and rule check for an Example 4F-style schedule."""
    U = U or C.units_4f()
    L = L or C.LOAD_4F
    ids = sorted(U)
    tm = {i: U[i]["init_status"] for i in ids}
    total, bad = 0.0, []
    for t, d in enumerate(L):
        on = [i for i in ids if round(sol_u[i, t]) == 1]
        lo, hi = sum(U[i]["pmin"] for i in on), sum(U[i]["pmax"] for i in on)
        if not lo <= d <= hi:
            bad.append(f"hour {t + 1} cannot serve load")
            return total, bad
        rest = d - lo
        total += sum(U[i]["no_load"] + U[i]["inc"] * U[i]["pmin"] for i in on)
        for i in sorted(on, key=lambda j: U[j]["inc"]):
            a = min(rest, U[i]["pmax"] - U[i]["pmin"])
            total += a * U[i]["inc"]
            rest -= a
        for i in ids:
            now = round(sol_u[i, t]) == 1
            if now and tm[i] < 0:
                if -tm[i] < U[i]["min_down"]:
                    bad.append(f"unit {i} restarted too soon, hour {t + 1}")
                total += U[i]["cold"] if -tm[i] >= U[i]["t_cold"] else U[i]["hot"]
            if not now and 0 < tm[i] < U[i]["min_up"]:
                bad.append(f"unit {i} stopped too soon, hour {t + 1}")
            tm[i] = (tm[i] + 1 if tm[i] > 0 else 1) if now else (tm[i] - 1 if tm[i] < 0 else -1)
    return total, bad


_FIG_414 = [(0, 1, 1, 0), (0, 1, 1, 0), (0, 1, 1, 1)] + [(0, 1, 1, 0)] * 5


def ex_5_5(fn):
    def body(r):
        U, L = C.units_4f(), C.LOAD_4F
        for case, want in ((1, 73439), (2, 73274)):
            r.close(f"Table 4.7, Case {case}", _need(fn(U, L, case=case), f"Case {case}")["cost"], want, 1.0)
        c2 = fn(U, L, case=2)
        r.equal("Case 2 runs peaker 4 in hour 3, as the book says", int(round(c2["u"][4, 2])), 1)
        s = _need(fn(U, L, case=3), "Case 3")
        r.close("Case 3, true optimum under the stated rules [reference]", s["cost"], 74004.62, 0.05)
        cost, bad = _walk_4f(s["u"])
        r.close("Separate walk through the schedule gives the same cost", cost, s["cost"], 0.01)
        r.true("Rules hold in that walk", not bad, "; ".join(bad))
        strict = _need(fn(U, L, case=3, end_effect="strict"), "Case 3 strict")
        r.close("Case 3 with no late starts [reference]", strict["cost"], 74109.88, 0.05)
        for t, row in enumerate(_FIG_414):
            r.equal(f"That schedule matches Figure 4.14, hour {t + 1}",
                    tuple(int(round(strict["u"][i, t])) for i in sorted(U)), row)
        r.close("Weak formulation reaches the same optimum", fn(U, L, case=3, formulation="weak")["cost"], 74004.62, 0.05)
        # Start-up price and the hours before t = 0. Load 625 MW needs unit 1 from the first hour.
        costs = {}
        for st in (-4, -3):
            v = C.units_4f()
            v[1]["init_status"] = st
            costs[st] = _need(fn(v, [625.0] * 8, case=3), f"unit 1 off {-st} h")["cost"]
        r.close("Off for t_cold hours is a cold start; one hour less is hot ($350 - $150)", costs[-4] - costs[-3], 200.0, 0.05)
        v = C.units_4f()
        v[1]["init_status"] = 1
        s1 = _need(fn(v, [300.0] * 8, case=3), "unit 1 on 1 h")
        r.equal("A unit on for 1 of its 4 minimum hours stays on 3 more",
                [int(round(s1["u"][1, t])) for t in range(3)], [1, 1, 1])
        v = C.units_4f()
        v[3]["init_status"] = -1
        s3 = _need(fn(v, [300.0] * 8, case=3), "unit 3 off 1 h")
        r.equal("A unit off for 1 of its 4 minimum hours stays off 3 more",
                [int(round(s3["u"][3, t])) for t in range(3)], [0, 0, 0])
        cost, bad = _walk_4f(s3["u"], v, [300.0] * 8)
        r.true("Rules hold in that schedule", not bad, "; ".join(bad))
    return _run("5.5", body)


def ex_5_6(fn):
    def body(r):
        U, L = C.units_4f(), C.LOAD_4F
        def walk(path):
            ids = sorted(U)
            return _walk_4f({(i, t): row[k] for t, row in enumerate(path) for k, i in enumerate(ids)})
        r.equal("Book's DP, N = 4: no solution (Table 4.7)", fn(U, L, n_keep=4, state="combination")["feasible"], False)
        for n in (8, 10):
            b = fn(U, L, n_keep=n, state="combination")
            r.close(f"Book's DP, N = {n}: Table 4.7", b["cost"], 74110, 1.0)
            r.equal(f"Book's DP, N = {n}: path is Figure 4.14", [tuple(x) for x in b["path"]], _FIG_414)
        allc = fn(U, L, state="combination")
        r.close("Book's DP keeping every state still misses the optimum", allc["cost"], 74109.88, 0.05)
        full = fn(U, L)
        r.close("Exact DP: same answer as the MILP [reference]", full["cost"], 74004.62, 0.05)
        costs = {}
        for st in (-4, -3):
            v = C.units_4f()
            v[1]["init_status"] = st
            costs[st] = fn(v, [625.0] * 8)["cost"]
        r.close("Off for t_cold hours is a cold start; one hour less is hot ($350 - $150)", costs[-4] - costs[-3], 200.0, 0.05)
        cost, bad = walk(full["path"])
        r.close("Walking its path gives the same cost", cost, full["cost"], 0.01)
        r.true("Rules hold along its path", not bad, "; ".join(bad))
    return _run("5.6", body)


def ex_5_7(fn):
    def body(r):
        U, L = C.units_4f(), C.LOAD_4F
        tight, weak = fn(U, L, "tight"), fn(U, L, "weak")
        r.true("Tight bound is at least the weak bound", tight >= weak - 1e-6, f"{tight:.2f} vs {weak:.2f}")
        r.true("Strictly better on this case", tight > weak + 1.0)
        r.true("Both are below the integer optimum", tight <= 74004.62 + 1e-6)
        r.close("Tight bound [reference]", tight, 72689.13, 0.5)
        r.close("Weak bound [reference]", weak, 72599.52, 0.5)
    return _run("5.7", body)


# ------------------------------------------------------------------- Module 6
def _validate_scuc(r, c, s, tag):
    """Independent feasibility check of any SCUC solution."""
    u, p = {k: int(round(v)) for k, v in s["u"].items()}, s["p"]
    bad = []
    for t in c["hours"]:
        if abs(sum(p[g, t] for g in c["gens"]) - c["system_load"][t]) > 1e-5:
            bad.append(f"balance hour {t}")
        for g, d in c["gens"].items():
            if p[g, t] > d["pmax"] * u[g, t] + 1e-6 or p[g, t] < d["pmin"] * u[g, t] - 1e-6:
                bad.append(f"limits unit {g} hour {t}")
    for g, d in c["gens"].items():
        st = [u[g, t] for t in c["hours"]]
        for t in range(1, len(st)):
            if st[t] and not st[t - 1] and sum(st[t:t + d["min_up"]]) < min(d["min_up"], len(st) - t):
                bad.append(f"min up unit {g} hour {t}")
            if st[t - 1] and not st[t] and sum(st[t:t + d["min_down"]]) > 0:
                bad.append(f"min down unit {g} hour {t}")
    r.true(f"{tag}: balance, limits and min up/down all hold", not bad, "; ".join(bad[:3]))


def _base_overload(c, s):
    idx = {b: i for i, b in enumerate(c["buses"])}
    worst = -math.inf
    for t in c["hours"]:
        inj = np.zeros(len(idx))
        for g in c["gens"]:
            inj[idx[g]] += s["p"][g, t]
        for b, mw in C.bus_loads(c, t).items():
            inj[idx[b]] -= mw
        worst = max(worst, max(abs(f) - ln["rate"] for f, ln in zip(_dc_flows(c, inj), c["lines"])))
    return worst


def _n1_worst(c, s):
    worst = -math.inf
    idx = {b: i for i, b in enumerate(c["buses"])}
    for t in c["hours"]:
        inj = np.zeros(len(idx))
        for g in c["gens"]:
            inj[idx[g]] += s["p"][g, t]
        for b, mw in C.bus_loads(c, t).items():
            inj[idx[b]] -= mw
        for k in range(len(c["lines"])):
            post = _dc_flows(c, inj, skip=k)
            for l in range(len(c["lines"])):
                worst = max(worst, abs(post[l]) - 1.25 * c["lines"][l]["rate"])
    return worst


def ex_6_1(fn):
    def body(r):
        c = C.case6_scuc()
        expect = dict(
            none=(79288.92, {1: "0" * 24, 2: "1" * 24, 3: "1" * 24}),
            base=(80244.56, {1: "1" * 24, 2: "1" * 24, 3: "0" * 24}),
            n1=(81873.47, {1: "1" * 24, 2: "1" * 24, 3: "0" * 11 + "1" * 9 + "0" * 4}),
        )
        for net, (cost, sched) in expect.items():
            s = fn(c, net)
            _need(s, net)
            r.close(f"{net}: cost [reference]", s["cost"], cost, 0.5)
            r.equal(f"{net}: commitment [reference]", C.format_schedule(c, s), sched)
            _validate_scuc(r, c, s, net)
            if net == "n1":
                w = _n1_worst(c, s)
                r.true("n1: rebuilding each outage finds no emergency-limit violation", w <= 1e-5,
                       f"margin {-w:.3f} MW")
        r.close("n1, lines reversed: same cost", _need(fn(_flip(c), "n1"), "lines reversed")["cost"], 81873.47, 0.5)
        tight = _with_rate(c, 2, 5, 31.0)
        ts = _need(fn(tight, "n1"), "line 2-5 tightened")
        over = _base_overload(tight, ts)
        r.true("n1 still enforces base-case limits", over <= 1e-5, f"worst excess {over:.3f} MW")
        ft = _flip(tight)
        r.true("...and in the reverse direction", _base_overload(ft, _need(fn(ft, "n1"), "tightened, reversed")) <= 1e-5)
        # If Pmin is ignored, cheap unit 2 would run below its raised 120 MW minimum here.
        floor = C.case6_scuc()
        floor["system_load"] = [100.0] * 24
        floor["gens"][2]["pmin"] = 120.0
        _validate_scuc(r, floor, _need(fn(floor, "none"), "raised Pmin"), "raised Pmin")
        # Variants that make the minimum times bind.
        down = C.case6_scuc()
        for g in down["gens"]:
            down["gens"][g]["startup"] = 0.0
        down["gens"][2]["min_down"] = 8
        _validate_scuc(r, down, _need(fn(down, "none"), "long minimum down time"), "long min down")
        up = C.case6_scuc()
        up["system_load"] = [165.0] * 12 + [300.0] + [165.0] * 11
        for g in up["gens"]:
            up["gens"][g]["min_up"] = 4
        _validate_scuc(r, up, _need(fn(up, "none"), "long minimum up time"), "long min up")
    return _run("6.1", body)


def ex_6_2(fn):
    def body(r):
        res = fn([1.0, 1.15, 1.2, 1.3])
        r.equal("Book's ratings", res[1.0]["feasible"], False)
        r.equal("Solver proved infeasibility, not just a failure", res[1.0]["status"], "provenInfeasible")
        r.equal("x1.15 is also proven infeasible, not timed out", res[1.15]["status"], "provenInfeasible")
        r.equal("x1.2", res[1.2]["feasible"], True)
        r.close("x1.2 cost [reference]", res[1.2]["cost"], 81873.47, 0.5)
        r.close("x1.3 cost [reference]", res[1.3]["cost"], 80253, 1.0)
    return _run("6.2", body)


def ex_6_3(fn):
    def body(r):
        c = C.case6_scuc()
        z = _need(fn(c), "lazy SCUC")
        r.true("Reports feasible", z.get("feasible") is True)
        r.close("Same optimum as the full model [reference]", z["cost"], 81873.47, 0.5)
        r.true("Far fewer security pairs than 2,640", z["n_cuts"] < 200, f"{z['n_cuts']} used")
        r.true("Result is N-1 secure when rebuilt", _n1_worst(c, z) <= 1e-5)
    return _run("6.3", body)


def ex_6_4(solve_fn, price):
    def body(r):
        c = C.case6_scuc()
        s = solve_fn(c, "n1")
        pr = price(c, s, "n1")
        r.close("Pricing LP cost equals the MILP cost", pr["cost"], s["cost"], 0.15)
        r.close("Hour 1 is uncongested [reference]", pr["lmp"][4, 0], 12.40, 0.02)
        r.close("Same LMP at bus 1, hour 1", pr["lmp"][1, 0], pr["lmp"][4, 0], 1e-4)
        r.close("Hour 19 bus 4 price [reference]", pr["lmp"][4, 18], 32.46, 0.05)
        r.true("Hour 19 prices separate", max(pr["lmp"][b, 18] for b in c["buses"]) - min(pr["lmp"][b, 18] for b in c["buses"]) > 5)
        # Moving load from bus 5 to bus 4 all day must change cost by the LMP difference.
        for tag, cv in (("base limit binding", _with_rate(c, 2, 5, 31.0)), ("lines reversed", _flip(_with_rate(c, 2, 5, 31.0)))):
            sv = _need(solve_fn(cv, "n1"), tag)
            pv = price(cv, sv, "n1")
            predicted = sum((pv["lmp"][4, t] - pv["lmp"][5, t]) * cv["system_load"][t] for t in cv["hours"])
            delta = 0.001
            costs = []
            for sign in (1, -1):
                moved = copy.deepcopy(cv)
                moved["load_share"][4] += sign * delta
                moved["load_share"][5] -= sign * delta
                costs.append(price(moved, sv, "n1")["cost"])
            r.close(f"{tag}: LMPs predict the cost of moving load", (costs[0] - costs[1]) / (2 * delta), predicted, 0.01)
    return _run("6.4", body)


def ex_6_5(solve_fn, price, settle):
    def body(r):
        c = C.case6_scuc()
        s = solve_fn(c, "n1")
        pr = price(c, s, "n1")
        st = settle(c, s, pr)
        for g, u in c["gens"].items():
            rev = sum(pr["lmp"][g, t] * pr["p"][g, t] for t in c["hours"])
            r.close(f"Unit {g} revenue = sum of LMP x P", st[g]["revenue"], rev, 0.01)
            r.true(f"Unit {g} uplift = max(0, cost - revenue)",
                   abs(st[g]["uplift"] - max(0.0, st[g]["cost"] - st[g]["revenue"])) < 1e-6)
            r.close(f"Unit {g} margin = revenue - cost", st[g]["margin"], st[g]["revenue"] - st[g]["cost"], 1e-6)
        r.equal("Unit 3 starts once", st[3]["starts"], 1)
        r.close("Total as-offered cost close to the MILP's", sum(st[g]["cost"] for g in st), s["cost"], 15.0)
        r.close("Unit 3 uplift [reference]", st[3]["uplift"], 1674.8, 1.0)
    return _run("6.5", body)


def ex_6_6(fn):
    def body(r):
        c = C.case6_scuc()
        s = fn(c, "n1", reserve=True)
        r.close("Cost with generator-loss reserve [reference]", s["cost"], 83921.53, 0.5)
        _validate_scuc(r, c, s, "reserve case")
        bad = []
        for t in c["hours"]:
            for g in c["gens"]:
                room = sum(c["gens"][j]["pmax"] * s["u"][j, t] - s["p"][j, t] for j in c["gens"] if j != g)
                if room < s["p"][g, t] - 1e-5:
                    bad.append((g, t))
        r.true("Headroom on the other units covers the loss of any one unit", not bad, str(bad[:3]))
        r.true("Costs more than without reserve", s["cost"] > 81873.47)
    return _run("6.6", body)


def ex_6_7(solve_fn, stress):
    def body(r):
        c = C.case6_scuc()
        lines = range(len(c["lines"]))
        none = solve_fn(c, "none")
        base = solve_fn(c, "base")
        n1 = solve_fn(c, "n1")
        tot, held = {}, {}
        for tag, s in (("none", none), ("base", base), ("n1", n1)):
            parts = [stress(c, s, k, c["hours"]) for k in lines]
            tot[tag] = sum(p["overload_mwh"] for p in parts)
            held[tag] = sum(p["no_redispatch_mwh"] for p in parts)
        r.close("N-1 schedule with re-dispatch: no overload", tot["n1"], 0.0, 1e-5)
        r.close("N-1 schedule, dispatch held: no overload", held["n1"], 0.0, 1e-5)
        r.close("Base schedule with re-dispatch, all outages [reference]", tot["base"], 15.74, 0.05)
        r.close("Base schedule, dispatch held, all outages [reference]", held["base"], 58.03, 0.1)
        r.close("No-network schedule with re-dispatch, all outages [reference]", tot["none"], 440.29, 0.5)
        r.close("No-network schedule, dispatch held, all outages [reference]", held["none"], 558.46, 0.5)
    return _run("6.7", body)
