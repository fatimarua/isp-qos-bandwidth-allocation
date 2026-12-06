#!/usr/bin/env python3
"""
Final project - Model 2 (QoS-aware extension) of the bandwidth-allocation LP.
Tecnicas de Optimizacion, UDLAP.

Model 1 = the baseline LP of Assessments II/III. It is NOT re-implemented here: its
results are read from results_a3.json, which is produced by solve_bandwidth_a3.py
(that script is left untouched). Model 2 is a separate LP:

    variables  x_i  committed rate of class i            [Mbps]
               s_i  capacity reserved for class i        [Mbps]
    max  c1 x1 + c2 x2
    s.t. s1 + s2 <= C
         s_i >= x_i + h_i          h_i = ell ln(1/epsT_i) / d_i      (M/M/1 delay tail)   (1)
         s_i >= x_i / rho_i        rho_i = root of P_B(rho, K_i) = epsL_i (M/M/1/K loss)  (2)
         L_i <= x_i <= D_i

With h_i = 0 and rho_i = 1 it reduces exactly to Model 1 (tested below).
Every QoS number in QOS0 is a SYNTHETIC design choice, not a measurement.

Usage:  python3 solve_bandwidth_a3.py   (optional: regenerates results_a3.json; the file shipped with
                                         the project is the original Assessment III run)
        python3 solve_bandwidth_qos.py  (Model 2 + 16 checks -> results_qos.json, tables/qos_*.md)
        python3 validate_queues_sim.py  (queue simulation of the formulas -> results_sim.json)
Requires: numpy, scipy (HiGHS), matplotlib.
"""
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, linprog

HERE = Path(__file__).resolve().parent
(HERE / "tables").mkdir(exist_ok=True)
(HERE / "figs").mkdir(exist_ok=True)

A3_JSON = HERE / "results_a3.json"
if not A3_JSON.exists():
    sys.exit("results_a3.json not found: run solve_bandwidth_a3.py first (Model 1 results).")
a3 = json.load(open(A3_JSON))
BASE = a3["base"]                                              # same instance as Assessment III
SCEN = [(sid, rec["change"]) for sid, rec in a3["scenarios"].items()]   # S0-S7, same numbering
TOL = 1e-6

# ----------------------------------------------------------------------------
# 1. QoS parameters (SYNTHETIC; see README for the rationale of each value)
# ----------------------------------------------------------------------------
QOS0 = dict(
    ell=0.012,          # mean packet size [Mbit] = 1500 bytes (Ethernet MTU convention)
    d=(0.020, 1.0),     # delay threshold per class [s]          (real-time, bulk)
    epsT=(0.01, 0.05),  # allowed P(sojourn time > d)             (real-time, bulk)
    K=(50, 500),        # buffer size per class [packets]
    epsL=(1e-3, 1e-2),  # allowed blocking probability P_B        (real-time, bulk)
)


def headroom(ell, d, epsT):
    """h = ell ln(1/epsT) / d  [Mbps]: M/M/1 requires s - x >= h so that P(T > d) <= epsT."""
    return ell * math.log(1.0 / epsT) / d


def pb(rho, K):
    """Blocking probability of an M/M/1/K queue (K = max packets in system)."""
    if abs(rho - 1.0) < 1e-12:
        return 1.0 / (K + 1)
    return (1.0 - rho) * rho ** K / (1.0 - rho ** (K + 1))


def rho_max(K, eps):
    """Largest utilization with P_B <= eps. If even rho = 1 meets eps, the loss target is
    inactive beyond stability and rho_max = 1 (the delay constraint already forces rho < 1)."""
    if pb(1.0, K) <= eps:
        return 1.0
    return brentq(lambda r: pb(r, K) - eps, 1e-9, 1.0, xtol=1e-14)


def derive(q):
    """Turn the raw QoS targets into the LP constants (h_i, rho_i)."""
    h = tuple(headroom(q["ell"], q["d"][i], q["epsT"][i]) for i in range(2))
    rho = tuple(rho_max(q["K"][i], q["epsL"][i]) for i in range(2))
    return dict(h=h, rho=rho, q=q)


NO_QOS = dict(h=(0.0, 0.0), rho=(1.0, 1.0), q=None)   # reduction case: Model 2 -> Model 1
DQ0 = derive(QOS0)

# ----------------------------------------------------------------------------
# 2. Model 2 as an LP: max c.u  s.t.  A u <= b,  u = (x1, x2, s1, s2) free (bounds are rows)
# ----------------------------------------------------------------------------
RNAMES = ["cap", "delay1", "delay2", "loss1", "loss2", "L1", "L2", "D1", "D2", "s1>=0", "s2>=0"]


def margins(P):
    return P["p1"] - P["k1"], P["p2"] - P["k2"]


def build2(P, dq):
    c1, c2 = margins(P)
    h, rho = dq["h"], dq["rho"]
    c = np.array([c1, c2, 0.0, 0.0])
    A = np.array([[0, 0, 1, 1],
                  [1, 0, -1, 0], [0, 1, 0, -1],
                  [1 / rho[0], 0, -1, 0], [0, 1 / rho[1], 0, -1],
                  [-1, 0, 0, 0], [0, -1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0],
                  [0, 0, -1, 0], [0, 0, 0, -1]], float)
    b = np.array([P["C"], -h[0], -h[1], 0, 0, -P["L1"], -P["L2"], P["D1"], P["D2"], 0, 0], float)
    return c, A, b


def solve2(P, dq, method="highs", extra=None):
    c, A, b = build2(P, dq)
    if extra is not None:                       # extra row (a, rhs): a.u <= rhs
        A = np.vstack([A, extra[0]])
        b = np.append(b, extra[1])
    return linprog(-c, A_ub=A, b_ub=b, bounds=[(None, None)] * 4, method=method)


def solve_dual2(P, dq):
    """min b.w s.t. A^T w = c, w >= 0 (u is free, so the dual constraints are equalities)."""
    c, A, b = build2(P, dq)
    return linprog(b, A_eq=A.T, b_eq=c, bounds=[(0, None)] * len(b), method="highs")


def need(P_or_none, x, dq):
    """Capacity that must be reserved to serve the committed rates x under the QoS targets."""
    h, rho = dq["h"], dq["rho"]
    return float(sum(max(x[i] + h[i], x[i] / rho[i]) for i in range(2)))


def feasible_closed_form(P, dq):
    """Model 2 is feasible iff L_i <= D_i and the SLA minimums can be served within C."""
    ok = P["L1"] <= P["D1"] and P["L2"] <= P["D2"]
    return ok and need(P, (P["L1"], P["L2"]), dq) <= P["C"] + 1e-9


def qos_indicators(P, x, s, dq):
    """Delay-tail probability, mean sojourn time and blocking probability per class at (x, s)."""
    q = dq["q"] or QOS0
    out = []
    for i in range(2):
        gap = s[i] - x[i]
        tail = math.exp(-gap * q["d"][i] / q["ell"]) if gap > 0 else 1.0
        mean_T = q["ell"] / gap if gap > 0 else math.inf
        out.append(dict(rho=x[i] / s[i], mean_delay_ms=1e3 * mean_T, p_exceed=tail,
                        p_block=pb(x[i] / s[i], q["K"][i]),
                        epsT=q["epsT"][i], epsL=q["epsL"][i]))
    return out


def analyse2(P, dq):
    """Solve Model 2 for instance P and collect the certificate pieces."""
    c, A, b = build2(P, dq)
    res = solve2(P, dq)
    if res.status != 0:
        return dict(feasible=False, status=res.status, msg=res.message)
    u = res.x
    x, s = u[:2], u[2:]
    z = float(c @ u)
    slack = b - A @ u
    w = -res.ineqlin.marginals                  # profit gain per unit of the right-hand side
    dres = solve_dual2(P, dq)
    # optimal face: range of x1, x2 over all optimal solutions (uniqueness check)
    face = (-c, -(z - 1e-6))
    rng = []
    for j in (0, 1):
        e = np.zeros(4)
        e[j] = 1.0
        mn =linprog(e, A_ub=np.vstack([A, face[0]]), b_ub=np.append(b, face[1]),
                     bounds=[(None, None)] * 4, method="highs")
        mx = linprog(-e, A_ub=np.vstack([A, face[0]]), b_ub=np.append(b, face[1]),
                     bounds=[(None, None)] * 4, method="highs")
        rng.append((float(mn.fun), float(-mx.fun)))
    return dict(feasible=True, x=x, s=s, z=z, slack=slack, w=w,
                binding=[RNAMES[i] for i in range(len(b)) if slack[i] < 1e-6],
                primal_viol=float(max(0.0, np.max(A @ u - b))),
                dual_value=float(dres.fun), dual_gap=float(dres.fun - z),
                dual_feas_viol=float(np.max(np.abs(A.T @ dres.x - c))),
                cs=float(np.max(np.abs(dres.x * slack))),
                unique=bool(all(hi - lo < 1e-5 for lo, hi in rng)), face=rng,
                ind=qos_indicators(P, x, s, dq), c=c)


def z_fast(P, dq):
    r = solve2(P, dq)
    return None if r.status != 0 else float(-r.fun)


def scan_check(P, dq, n=200001):
    """Independent check: 1-D scan over x1 (class 2 and the reservations are then forced) + refinement."""
    c1, c2 = margins(P)
    h, rho = dq["h"], dq["rho"]

    def f(x1):
        s1 = np.maximum(x1 + h[0], x1 / rho[0])
        S2 = P["C"] - s1
        x2 = np.minimum.reduce([np.full_like(x1, P["D2"]), S2 - h[1], rho[1] * S2])
        ok = x2 >= P["L2"] - 1e-12
        x2 = np.where(c2 >= 0, x2, P["L2"])
        return np.where(ok, c1 * x1 + c2 * x2, -np.inf)

    g = np.linspace(P["L1"], P["D1"], n)
    v = f(g)
    if not np.isfinite(v).any():
        return None
    i = int(np.argmax(v))
    lo, hi = g[max(i - 1, 0)], g[min(i + 1, n - 1)]
    for _ in range(200):                         # golden-section refinement (profit is concave in x1)
        m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if f(np.array([m1]))[0] < f(np.array([m2]))[0]:
            lo = m1
        else:
            hi = m2
    return float(max(v[i], f(np.array([(lo + hi) / 2]))[0]))


def tex_free(v, d=1):
    return f"{v:,.{d}f}"


# ----------------------------------------------------------------------------
# 3. Run all experiments
# ----------------------------------------------------------------------------
TESTS = []


def check(name, cond, detail=""):
    TESTS.append((name, bool(cond), detail))
    print(("PASS  " if cond else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    assert cond, name


print("=== QoS-derived LP constants (synthetic targets) ===")
print("h  [Mbps] =", np.round(DQ0["h"], 6), "| rho_max =", np.round(DQ0["rho"], 6))
for i in range(2):
    print(f"class {i + 1}: P_B(rho_max, K) = {pb(DQ0['rho'][i], QOS0['K'][i]):.3e} (target {QOS0['epsL'][i]:.0e})")

# --- T1: baseline (Model 1) reproduces the values printed in the Assessment III report -----------
REPORT_Z = {"S0": 110500.0, "S1": 96500.0, "S2": 121000.0, "S3": 110500.0, "S4": 106000.0,
            "S5": 124000.0, "S6": 70000.0, "S7": 67000.0}                    # Table 5 of the report
REPORT_X = {"S0": (450, 550), "S1": (450, 350), "S2": (450, 700), "S3": (450, 550),
            "S4": (400, 600), "S5": (600, 400), "S6": (300, 700), "S7": (300, 700)}
REPORT_MINSLA_GAP = {"S0": 61.54, "S1": 55.96, "S2": 64.88, "S3": 47.06, "S4": 30.19,
                     "S5": 65.73, "S6": 65.00, "S7": 66.42}                  # Table 6 of the report
for sid, _ in SCEN:
    r = a3["scenarios"][sid]
    assert abs(r["z"] - REPORT_Z[sid]) < 1e-6 and np.allclose([r["x1"], r["x2"]], REPORT_X[sid]), sid
    assert abs(round(r["min_sla"]["gap_pct"], 2) - REPORT_MINSLA_GAP[sid]) < 1e-9, sid
check("T1 Model 1 (results_a3.json) reproduces Tables 5-6 of the report in S0-S7", True)

# --- T2: reduction Model 2 -> Model 1 -------------------------------------------------------------
red = {}
for sid, ch in SCEN:
    P = {**BASE, **ch}
    r = analyse2(P, NO_QOS)
    red[sid] = r
    m1 = a3["scenarios"][sid]
    assert r["feasible"] and abs(r["z"] - m1["z"]) < TOL, (sid, r["z"], m1["z"])
    if r["unique"]:
        assert np.allclose(r["x"], [m1["x1"], m1["x2"]], atol=1e-6), sid
    else:
        assert sid == "S6"                       # only the tie has alternative optima (as in Assessment III)
check("T2 reduction: Model 2 with h=0, rho=1 equals Model 1 in S0-S7 (value, allocation)", True)

# --- T3..T7 per scenario -------------------------------------------------------------------------
M2 = {}
for sid, ch in SCEN:
    P = {**BASE, **ch}
    r = analyse2(P, DQ0)
    M2[sid] = (P, r)
    assert feasible_closed_form(P, DQ0) == r["feasible"], (sid, "closed-form feasibility disagrees")
check("T3 closed-form feasibility test agrees with HiGHS status in S0-S7", True)

extra_cases = [{"C": 300.0}, {"C": 350.0}, {"C": 380.0}, {"L1": 440.0, "L2": 500.0, "C": 700.0},
               {"L2": 700.0, "C": 1000.0}, {"L1": 460.0}, {"C": 400.0, "L1": 300.0}]
for ch in extra_cases:
    P = {**BASE, **ch}
    r = analyse2(P, DQ0)
    assert feasible_closed_form(P, DQ0) == r["feasible"], (ch, r.get("status"))
check("T3b closed-form feasibility agrees with HiGHS on 7 extra stress cases (incl. infeasible ones)", True)

for sid, (P, r) in M2.items():
    if not r["feasible"]:
        continue
    assert r["primal_viol"] < 1e-7, (sid, r["primal_viol"])
    assert abs(r["dual_gap"]) < 1e-6 and r["dual_feas_viol"] < 1e-7 and r["cs"] < 1e-6, (sid, r)
check("T4 primal feasibility, separately solved dual, zero duality gap, complementary slackness",
      True, "all feasible scenarios")

for sid, (P, r) in M2.items():
    if not r["feasible"]:
        continue
    zs = scan_check(P, DQ0)
    assert zs is not None and abs(zs - r["z"]) < 1e-3, (sid, zs, r["z"])
check("T5 independent 1-D scan + golden-section refinement agrees with HiGHS (|dz| < 1e-3 MXN)", True)

for sid, (P, r) in M2.items():
    if not r["feasible"]:
        continue
    for i, ind in enumerate(r["ind"]):
        assert ind["p_exceed"] <= ind["epsT"] + 1e-9 and ind["p_block"] <= ind["epsL"] + 1e-9, (sid, i, ind)
check("T6 delay-tail and blocking probabilities at the optimum meet their targets (formulas)", True)

for sid, (P, r) in M2.items():
    if r["feasible"]:
        assert r["z"] <= a3["scenarios"][sid]["z"] + 1e-6, sid
check("T7 Model 2 profit <= Model 1 profit (QoS cannot raise profit) in every scenario", True)

for sid, (P, r) in M2.items():
    if not r["feasible"]:
        continue
    zd = solve2(P, DQ0, method="highs-ds")
    zi = solve2(P, DQ0, method="highs-ipm")
    assert zd.status == 0 and zi.status == 0 and abs(-zd.fun - -zi.fun) < 1e-4, sid
check("T8 dual simplex and interior point give the same Model 2 optimum (|dz| < 1e-4)", True)

# --- T9 formula unit tests ----------------------------------------------------------------------
for K in (1, 10, 50, 500):
    assert abs(pb(1.0, K) - 1.0 / (K + 1)) < 1e-15
    assert 0.0 <= pb(1e-9, K) <= 2e-9                # P_B ~ rho^K for small rho
rs = np.linspace(0.01, 0.999, 400)
assert all(pb(rs[j + 1], 50) > pb(rs[j], 50) for j in range(len(rs) - 1)), "P_B must increase in rho"
for K, e in [(50, 1e-3), (20, 1e-3), (100, 1e-3), (500, 1e-4)]:
    r_ = rho_max(K, e)
    assert abs(pb(r_, K) - e) < 1e-12 and r_ < 1.0
assert rho_max(500, 1e-2) == 1.0                     # P_B(1,500) = 1/501 < 1e-2: loss target inactive
assert abs(headroom(0.012, 0.020, 0.01) - 0.012 * math.log(100) / 0.020) < 1e-15
assert abs(math.exp(-headroom(0.012, 0.020, 0.01) * 0.020 / 0.012) - 0.01) < 1e-12
check("T9 formula unit tests (P_B(1,K)=1/(K+1), monotone, root property, h round-trip)", True)

# --- Shadow prices of Model 2: dual value vs one-sided finite differences ------------------------
PAR = {"C": ("cap", +1), "D1": ("D1", +1), "D2": ("D2", +1), "L1": ("L1", -1), "L2": ("L2", -1)}
DELTA = 0.5
shadow = {}
P0, r0 = M2["S0"]
for par, (row, sign) in PAR.items():
    w = sign * r0["w"][RNAMES.index(row)]            # dz/d(param) according to the dual
    zp = z_fast({**P0, par: P0[par] + DELTA}, DQ0)
    zm = z_fast({**P0, par: P0[par] - DELTA}, DQ0)
    up = None if zp is None else (zp - r0["z"]) / DELTA
    dn = None if zm is None else (r0["z"] - zm) / DELTA
    valid = up is not None and dn is not None and abs(up - w) < 1e-6 and abs(dn - w) < 1e-6
    shadow[par] = dict(dual=float(w), fd_up=up, fd_down=dn, valid=bool(valid))
    print(f"shadow price of {par:>2}: dual={w:9.4f} | FD+={up} | FD-={dn} | two-sided valid: {valid}")
check("T10 dual value equals the finite difference on at least the up- or down-side for every parameter",
      all((s["fd_up"] is not None and abs(s["fd_up"] - s["dual"]) < 1e-6) or
          (s["fd_down"] is not None and abs(s["fd_down"] - s["dual"]) < 1e-6) for s in shadow.values()))

# linear ranges of the capacity and D1 prices (same method as Assessment III)
def linear_range(param, grid, sh, z0, base_val):
    zs = {v: z_fast({**BASE, param: float(v)}, DQ0) for v in grid}
    ok = lambda v: zs[v] is not None and abs(zs[v] - (z0 + sh * (v - base_val))) < 1e-6
    vals = sorted(grid)
    i0 = vals.index(base_val)
    lo = hi = base_val
    for v in reversed(vals[:i0]):
        if ok(v):
            lo = v
        else:
            break
    for v in vals[i0 + 1:]:
        if ok(v):
            hi = v
        else:
            break
    return lo, hi


z2_0 = r0["z"]
rangeC = linear_range("C", [float(v) for v in range(350, 1501)], shadow["C"]["dual"], z2_0, BASE["C"])
rangeD1 = linear_range("D1", [float(v) for v in range(200, 1001)], shadow["D1"]["dual"], z2_0, BASE["D1"])
print("Model 2 capacity price valid for C in", rangeC, "| D1 price valid for D1 in", rangeD1)

# --- T11 dual-based prediction only inside the validity range ------------------------------------
pred = {}
for sid, par, newv in [("S1", "C", 800.0), ("S2", "C", 1200.0), ("S5", "D1", 600.0)]:
    lo, hi = rangeC if par == "C" else rangeD1
    inside = lo <= newv <= hi
    obs = M2[sid][1]["z"] - z2_0
    p = shadow[par]["dual"] * (newv - BASE[par])
    pred[sid] = dict(par=par, new=newv, predicted=p, observed=obs, inside_range=inside)
    if inside:
        assert abs(p - obs) < 1e-6, (sid, p, obs)
    print(f"{sid}: {par}->{newv:g}  inside validity range: {inside} | dual prediction {p:,.2f} | observed {obs:,.2f}")
check("T11 dual-based dz prediction equals the observed dz whenever the change lies inside the range", True)

# --- T12 optimal-face uniqueness + Model 1 requirement under QoS --------------------------------
print("uniqueness (Model 2):", {sid: M2[sid][1].get("unique") for sid in M2})

# ----------------------------------------------------------------------------
# 4. Comparison table: Model 1 vs Model 2 in S0-S7 (equal instances, equal objective)
# ----------------------------------------------------------------------------
rows, out_json = [], {}
for sid, ch in SCEN:
    P, r = M2[sid]
    m1 = a3["scenarios"][sid]
    z1 = m1["z"]
    x1v = (m1["x1"], m1["x2"])
    need1 = need(P, x1v, DQ0)
    rec = dict(change=ch, z1=z1, model1_x=list(x1v), model1_qos_reserve_needed=need1,
               model1_capacity_shortfall=max(0.0, need1 - P["C"]))
    # baseline policies from Assessment III: can they serve their rates under the QoS targets?
    for key in ("min_sla", "proportional"):
        pol = m1[key]
        rec[key + "_qos_reserve_needed"] = need(P, pol["x"], DQ0)
        rec[key + "_qos_feasible"] = bool(pol["feasible"] and need(P, pol["x"], DQ0) <= P["C"] + 1e-9)
    if r["feasible"]:
        ind = r["ind"]
        rec.update(feasible=True, z2=r["z"], cost=z1 - r["z"], cost_pct=100 * (z1 - r["z"]) / z1,
                   x=list(map(float, r["x"])), s=list(map(float, r["s"])),
                   util=float(r["s"].sum() / P["C"]), binding=r["binding"], unique=r["unique"],
                   dual=dict(zip(RNAMES, map(float, r["w"]))), indicators=ind,
                   certificate=dict(primal_viol=r["primal_viol"], dual_value=r["dual_value"],
                                    gap=r["dual_gap"], cs=r["cs"]))
        rows.append((sid, "yes", z1, r["z"], z1 - r["z"], 100 * (z1 - r["z"]) / z1,
                     r["x"][0], r["x"][1], r["s"][0], r["s"][1], ind[0]["rho"], ind[1]["rho"],
                     ", ".join(r["binding"] if r["binding"] else ["-"]),
                     need1, rec["model1_capacity_shortfall"]))
    else:
        rec.update(feasible=False, z2=None, status=r["msg"])
        rows.append((sid, "NO", z1, None, None, None, None, None, None, None, None, None, "-", need1,
                     rec["model1_capacity_shortfall"]))
    out_json[sid] = rec

hdr = ["ID", "M2 feasible", "z1* [MXN/mo]", "z2* [MXN/mo]", "QoS cost [MXN/mo]", "Cost [%]", "x1", "x2",
       "s1", "s2", "rho1", "rho2", "Binding rows (M2)", "M1 x* needs reserve [Mbps]", "Shortfall vs C [Mbps]"]


def fmt(v, d=1):
    return "-" if v is None else (f"{v:,.{d}f}" if isinstance(v, float) else str(v))


md = ["| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
csv = [",".join(hdr)]
for rw in rows:
    cells = [rw[0], rw[1]] + [fmt(v, 2 if k == 5 else (4 if k in (10, 11) else 1))
                             for k, v in enumerate(rw[2:], start=2)]
    md.append("| " + " | ".join(cells) + " |")
    csv.append(",".join('"' + c + '"' for c in cells))
(HERE / "tables" / "qos_comparison.md").write_text("\n".join(md) + "\n")
(HERE / "tables" / "qos_comparison.csv").write_text("\n".join(csv) + "\n")
print("\n" + "\n".join(md))

# QoS performance per class at the optimum
pm = ["| ID | class | rho | mean delay [ms] | P(T>d) | target | P_B | target |", "|---|---|---|---|---|---|---|---|"]
for sid, _ in SCEN:
    r = M2[sid][1]
    if r["feasible"]:
        for i, ind in enumerate(r["ind"], start=1):
            pm.append(f"| {sid} | {i} | {ind['rho']:.4f} | {ind['mean_delay_ms']:.3f} | {ind['p_exceed']:.4f} | "
                      f"{ind['epsT']:g} | {ind['p_block']:.2e} | {ind['epsL']:g} |")
(HERE / "tables" / "qos_performance.md").write_text("\n".join(pm) + "\n")
print("\n" + "\n".join(pm))

# ----------------------------------------------------------------------------
# 5. Sweeps: capacity (Model 1 vs Model 2) and QoS targets (baseline instance)
# ----------------------------------------------------------------------------
Cs = np.arange(350, 1301, 5.0)
z1c = np.array([z_fast({**BASE, "C": float(C)}, NO_QOS) for C in Cs], float)
z2c = np.array([np.nan if z_fast({**BASE, "C": float(C)}, DQ0) is None else z_fast({**BASE, "C": float(C)}, DQ0)
                for C in Cs], float)
assert np.all(np.isfinite(z1c))
assert np.all(z2c[np.isfinite(z2c)] <= z1c[np.isfinite(z2c)] + 1e-6)
C_min_qos = need(BASE, (BASE["L1"], BASE["L2"]), DQ0)
print(f"smallest feasible capacity: Model 1 = {BASE['L1'] + BASE['L2']:.1f} Mbps | Model 2 = {C_min_qos:.3f} Mbps")


def sweep(name, key, values, make):
    out = []
    for v in values:
        q = make(v)
        dq = derive(q)
        r = analyse2(BASE, dq)
        z1 = a3["scenarios"]["S0"]["z"]
        if r["feasible"]:
            ind = r["ind"][0]
            out.append(dict(value=v, z2=r["z"], cost=z1 - r["z"], cost_pct=100 * (z1 - r["z"]) / z1,
                            x=list(map(float, r["x"])), h1=dq["h"][0], rho1=dq["rho"][0],
                            binding1=[b_ for b_ in r["binding"] if b_ in ("delay1", "loss1")]))
        else:
            out.append(dict(value=v, z2=None, cost=math.inf))   # QoS targets not satisfiable within C
    return out


def with_(**kw):
    def make(v):
        q = {k: (list(val) if isinstance(val, tuple) else val) for k, val in QOS0.items()}
        for k, idx in kw.items():
            q[k][idx] = v
        return {k: tuple(val) if isinstance(val, list) else val for k, val in q.items()}
    return make


K1s = [5, 10, 20, 50, 100, 200, 500, 1000, 5000]
eps_list = [1e-2, 1e-3, 1e-4, 1e-5]
sw_K = {e: sweep("K1", "K", K1s, lambda v, e=e: {**with_(K=0)(v), "epsL": (e, QOS0["epsL"][1])}) for e in eps_list}
d1s = [0.005, 0.010, 0.020, 0.050, 0.100, 0.150]
sw_d = sweep("d1", "d", d1s, with_(d=0))
ell_s = [0.006, 0.012, 0.024]
sw_ell = sweep("ell", "ell", ell_s, lambda v: {**QOS0, "ell": v})
for e in eps_list:
    print(f"epsL1={e:g}: cost by K1 ->", [(r['value'], round(r['cost'], 1)) for r in sw_K[e]])
print("d1 sweep (s, cost):", [(r["value"], round(r["cost"], 1)) for r in sw_d])
print("ell sweep (Mbit, cost):", [(r["value"], round(r["cost"], 1)) for r in sw_ell])
# monotonicity expectations from the model structure (tested, not assumed)
for e in eps_list:
    cs = [r["cost"] for r in sw_K[e]]
    assert all(cs[i + 1] <= cs[i] + 1e-6 for i in range(len(cs) - 1)), ("cost must not rise with K1", e)
for i in range(len(eps_list) - 1):
    assert all(a["cost"] <= b_["cost"] + 1e-6 for a, b_ in zip(sw_K[eps_list[i]], sw_K[eps_list[i + 1]])), "stricter loss target cannot cost less"
assert all(sw_d[i + 1]["cost"] <= sw_d[i]["cost"] + 1e-6 for i in range(len(sw_d) - 1)), "looser delay cannot cost more"
check("T13 sweeps behave as the model implies: cost falls with K1 and d1, rises with stricter loss targets", True)

# ----------------------------------------------------------------------------
# 5b. Closed-form checks (hand-derived, independent of the LP solver)
# ----------------------------------------------------------------------------
c1_0, c2_0 = margins(BASE)
rho1_ = DQ0["rho"][0]
# T14: with D1 and loss1 binding, one Mbps of D1 needs 1/rho1 Mbps of reserve that would earn c2 elsewhere
#      => dz/dD1 = c1 - c2/rho1 ; dz/dC = c2 (class 2 absorbs the marginal capacity)
check("T14 closed-form shadow prices in S0: dz/dD1 = c1 - c2/rho1, dz/dC = c2",
      abs(shadow["D1"]["dual"] - (c1_0 - c2_0 / rho1_)) < 1e-6 and abs(shadow["C"]["dual"] - c2_0) < 1e-6,
      f"D1: {c1_0 - c2_0 / rho1_:.4f}, C: {c2_0:.1f}")
# T15: QoS moves the decision threshold. Per reserved Mbps, class 1 earns c1*rho1 and class 2 earns c2*rho2
#      => the allocation flips at c1* = c2 / rho1 (Model 1: c1* = c2). Tested on both sides of c1*.
c1_star = c2_0 / rho1_
flip = {}
for c1v in (c1_star - 1.0, c1_star + 1.0):
    flip[c1v] = analyse2({**BASE, "k1": BASE["p1"] - c1v}, DQ0)["x"][0]
lo_, hi_ = flip[c1_star - 1.0], flip[c1_star + 1.0]
check("T15 Model 2 decision flips at c1* = c2/rho1 (not at c2): class 1 shrinks below it, saturates above it",
      lo_ < BASE["D1"] - 1.0 and abs(hi_ - BASE["D1"]) < 1e-6,
      f"c1*={c1_star:.2f}; x1({c1_star - 1:.2f})={lo_:.1f}, x1({c1_star + 1:.2f})={hi_:.1f}")
# T16: sensitivity to the QoS parameter set. QOS_Y: bulk class aligned with Y.1541 class 4 (IPLR 1e-3, IPTD 1 s)
#      instead of the looser 1e-2 loss target of QOS0. Y.1541 (12/2011) Table 1: class 0/1 IPLR 1e-3, class 4 IPLR 1e-3.
QOS_Y = {**QOS0, "epsL": (1e-3, 1e-3)}
DQY = derive(QOS_Y)
altY = {}
for sid, ch in SCEN:
    P = {**BASE, **ch}
    r = analyse2(P, DQY)
    z1_ = a3["scenarios"][sid]["z"]
    altY[sid] = dict(feasible=r["feasible"], z2=r.get("z"), cost=(z1_ - r["z"]) if r["feasible"] else None,
                     x=list(map(float, r["x"])) if r["feasible"] else None)
    assert (not r["feasible"]) or r["z"] <= (M2[sid][1]["z"] if M2[sid][1]["feasible"] else 1e18) + 1e-6, sid
check("T16 stricter bulk loss target (QOS_Y) never raises profit relative to QOS0 in S0-S7", True,
      f"rho_max = {DQY['rho'][0]:.4f}, {DQY['rho'][1]:.4f}")
print("QOS_Y (bulk loss 1e-3) cost vs Model 1:",
      {s: (round(v['cost'], 1) if v['cost'] is not None else None) for s, v in altY.items()})

# ----------------------------------------------------------------------------
# 6. Figure (colors and styles reused from the Assessment III figures)
# ----------------------------------------------------------------------------
BLUE, ORANGE, GREY, GREEN, RED = "#1f77b4", "#d95f02", "#666666", "#2a9d3f", "#b2182b"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.6))
a1.plot(Cs, z1c, color=BLUE, lw=2.0, label="Model 1 (no QoS)")
a1.plot(Cs, z2c, color=ORANGE, lw=2.0, ls="--", label="Model 2 (QoS)")
a1.plot([BASE["C"]], [a3["scenarios"]["S0"]["z"]], "o", color=RED, zorder=5)
a1.set_xlabel("Link capacity $C$ [Mbps]")
a1.set_ylabel("Optimal profit [MXN/month]")
a1.set_title("Profit versus capacity", fontsize=10)
a1.legend(fontsize=8, frameon=False, loc="lower right")
styles = {1e-2: (BLUE, "-", "o"), 1e-3: (ORANGE, "--", "s"), 1e-4: (GREEN, "-.", "^"), 1e-5: (GREY, ":", "D")}
for e in eps_list:
    col, ls, mk = styles[e]
    a2.plot(K1s, [r["cost"] if math.isfinite(r["cost"]) else np.nan for r in sw_K[e]], color=col, ls=ls, marker=mk, ms=4, lw=1.6, label=f"$\\epsilon_L^{{(1)}}$ = {e:g}")
a2.set_xscale("log")
a2.set_xlabel("Real-time buffer $K_1$ [packets]")
a2.set_ylabel("QoS cost $z_1^*-z_2^*$ [MXN/month]")
a2.set_title("Cost of QoS at baseline (S0)", fontsize=10)
a2.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(HERE / "figs" / "fig_qos_capacity_cost.pdf")
plt.close(fig)

# ----------------------------------------------------------------------------
# 7. Dump
# ----------------------------------------------------------------------------
try:
    from scipy.optimize._highspy import _core
    highs_version = _core._Highs().version()
except Exception:                                # pragma: no cover
    highs_version = "unavailable"
env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
           matplotlib=matplotlib.__version__, highs=highs_version, platform=platform.platform(),
           solver="HiGHS via scipy.optimize.linprog (default tolerances)")
json.dump(dict(qos_parameters=dict(QOS0, derived_h=DQ0["h"], derived_rho=DQ0["rho"]),
               scenarios=out_json, shadow_prices_S0=shadow,
               validity_ranges=dict(C=rangeC, D1=rangeD1), dual_predictions=pred,
               alt_parameter_set_QOS_Y=dict(params=QOS_Y, derived_h=DQY["h"], derived_rho=DQY["rho"], scenarios=altY),
               decision_flip=dict(c1_star_model2=c1_star, c1_star_model1=c2_0),
               smallest_feasible_capacity=dict(model1=BASE["L1"] + BASE["L2"], model2=C_min_qos),
               sweeps=dict(K1_by_epsL1={str(e): sw_K[e] for e in eps_list}, d1=sw_d, ell=sw_ell),
               capacity_sweep=dict(C=Cs.tolist(), z1=z1c.tolist(), z2=[None if np.isnan(v) else v for v in z2c]),
               tests=[dict(name=n, passed=p, detail=d) for n, p, d in TESTS], environment=env),
          open(HERE / "results_qos.json", "w"), indent=2)
print("environment:", env)
print(f"ALL {len(TESTS)} QOS CHECKS PASSED")
