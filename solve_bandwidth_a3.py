#!/usr/bin/env python3
"""
Research Assessment III - Compare, validate and improve the bandwidth-allocation LP
Tecnicas de Optimizacion, UDLAP.

Continues Assessment II (same model (P), same baseline instance). It:
  1. solves scenarios S0-S7 with HiGHS and cross-checks each one with a full
     vertex enumeration;
  2. compares the LP against two simple feasible policies (minimum-SLA and
     demand-proportional share), reporting feasibility violation and gap;
  3. verifies optimality per scenario (dual solved separately, duality gap,
     complementary slackness) and with a closed-form greedy (continuous knapsack);
  4. compares two HiGHS configurations (dual simplex vs interior point):
     objective, iterations and median run time;
  5. computes validity ranges of the shadow prices and a margin sweep;
  6. evaluates an illustrative utilization-headroom extension x1+x2 <= rho*C;
  7. writes every table (tables/a3_*.tex), figure (figs/fig_a3_*.pdf) and
     results_a3.json used in the report.

Usage: python3 solve_bandwidth_a3.py
Requires: numpy, scipy (HiGHS), matplotlib.
"""
import itertools
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import scipy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
(HERE / "tables").mkdir(exist_ok=True)
(HERE / "figs").mkdir(exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Instance (same synthetic baseline as Assessment II)
# ----------------------------------------------------------------------------
BASE = dict(
    C=1000.0,  # link capacity [Mbps]
    L1=200.0,  # SLA minimum, real-time [Mbps]
    L2=150.0,  # SLA minimum, bulk data [Mbps]
    D1=450.0,  # demand, real-time [Mbps]
    D2=700.0,  # demand, bulk data [Mbps]
    p1=240.0,  # price real-time [MXN / Mbps / month]
    p2=100.0,  # price bulk data [MXN / Mbps / month]
    k1=80.0,   # variable cost real-time [MXN / Mbps / month]
    k2=30.0,   # variable cost bulk data [MXN / Mbps / month]
)
CNAMES = ["cap", "L1", "L2", "D1", "D2"]
LABEL = {"cap": "$C$", "L1": "$L_1$", "L2": "$L_2$", "D1": "$D_1$", "D2": "$D_2$",
         "nn1": "$x_1\\ge 0$", "nn2": "$x_2\\ge 0$"}
TOL_BIND = 1e-6
TOL = 1e-6
N_REPS = 100  # repetitions for the run-time measurement (median is reported)

SCEN = [
    ("S0", "Baseline", {}),
    ("S1", "$C=800$ (capacity cut)", {"C": 800.0}),
    ("S2", "$C=1200$ (capacity upgrade)", {"C": 1200.0}),
    ("S3", "$L_1=300$ (stricter real-time SLA)", {"L1": 300.0}),
    ("S4", "$L_2=600$ (stricter bulk SLA)", {"L2": 600.0}),
    ("S5", "$D_1=600$ (real-time demand growth)", {"D1": 600.0}),
    ("S6", "$k_1=170$, i.e. $c_1=70=c_2$ (tie)", {"k1": 170.0}),
    ("S7", "$k_1=180$, i.e. $c_1=60<c_2$ (margin flip)", {"k1": 180.0}),
]


def margins(P):
    return P["p1"] - P["k1"], P["p2"] - P["k2"]


def build(P):
    """max c^T x s.t. A x <= b (rows: cap, L1, L2, D1, D2)."""
    c = np.array(margins(P))
    A = np.array([[1, 1], [-1, 0], [0, -1], [1, 0], [0, 1]], float)
    b = np.array([P["C"], -P["L1"], -P["L2"], P["D1"], P["D2"]], float)
    return c, A, b


def solve(P, method="highs", presolve=True):
    c, A, b = build(P)
    return linprog(-c, A_ub=A, b_ub=b, bounds=[(0, None), (0, None)], method=method,
                   options={"presolve": presolve})


def solve_dual(P):
    """min b^T w s.t. A^T w >= c, w >= 0."""
    c, A, b = build(P)
    return linprog(b, A_ub=-A.T, b_ub=-c, bounds=[(0, None)] * 5, method="highs")


def vertices(P):
    """Enumerate every feasible intersection of 2 constraint lines."""
    c, A, b = build(P)
    A2 = np.vstack([A, [[-1, 0], [0, -1]]])
    b2 = np.concatenate([b, [0, 0]])
    names = CNAMES + ["nn1", "nn2"]
    out = []
    for i, j in itertools.combinations(range(7), 2):
        M = A2[[i, j]]
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        x = np.linalg.solve(M, b2[[i, j]])
        if np.all(A2 @ x <= b2 + 1e-9) and not any(np.allclose(x, v[0]) for v in out):
            out.append((x, (names[i], names[j]), float(c @ x)))
    return out


def analyse(P):
    """Solve a scenario with HiGHS; cross-check with vertex enumeration."""
    c, A, b = build(P)
    res = solve(P)
    if res.status != 0:
        return dict(feasible=False, status=res.message)
    x = res.x
    z = float(c @ x)
    V = vertices(P)
    zmax = max(v[2] for v in V)
    assert abs(zmax - z) < TOL, (zmax, z)  # solver == vertex enumeration
    slack = b - A @ x
    binding = [CNAMES[i] for i in range(5) if slack[i] < TOL_BIND]
    opt_vertices = [v for v in V if abs(v[2] - zmax) < 1e-9]
    unique = len(opt_vertices) == 1
    x1_range = (min(v[0][0] for v in opt_vertices), max(v[0][0] for v in opt_vertices))
    shadow = -res.ineqlin.marginals  # profit gain per unit of b
    return dict(feasible=True, x=x, z=z, slack=slack, binding=binding, unique=unique,
                x1_range=x1_range, shadow=shadow, res=res, vertices=V, c=c, A=A, b=b)


def z_fast(P):
    """Optimal profit only (None if infeasible); used for sweeps and ranges."""
    c, _, _ = build(P)
    res = solve(P)
    return None if res.status != 0 else float(c @ res.x)


def tex_num(v, d=1):
    return f"{v:,.{d}f}".replace(",", "{,}")


def tex_delta(dz, d=1):
    if abs(dz) < 1e-9:
        return "0.0"
    return ("$-$" + tex_num(-dz, d)) if dz < 0 else ("$+$" + tex_num(dz, d))


def write_table(name, header, rows, colspec):
    body = ("\\begin{tabular}{" + colspec + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n"
            + "\n".join(r + " \\\\" for r in rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (HERE / "tables" / name).write_text(body)


# ----------------------------------------------------------------------------
# 2. Policies and closed-form greedy
# ----------------------------------------------------------------------------
def greedy(P):
    """Continuous knapsack: fill the residual capacity by decreasing margin."""
    c = margins(P)
    L = np.array([P["L1"], P["L2"]])
    D = np.array([P["D1"], P["D2"]])
    R = P["C"] - L.sum()
    y = np.zeros(2)
    for i in sorted([0, 1], key=lambda k: -c[k]):  # stable: ties keep class 1 first
        if c[i] > 0:
            take = min(D[i] - L[i], R)
            y[i] = take
            R -= take
    return L + y


def policies(P):
    L = np.array([P["L1"], P["L2"]])
    D = np.array([P["D1"], P["D2"]])
    return {
        "min_sla": L.copy(),
        "proportional": P["C"] * D / D.sum(),
    }


def violation(P, xv):
    """Max constraint violation [Mbps] of the point xv (0 if feasible)."""
    _, A, b = build(P)
    return float(max(0.0, np.max(A @ xv - b), np.max(-xv)))


# ----------------------------------------------------------------------------
# 3. Baseline solve + checks (same as Assessment II)
# ----------------------------------------------------------------------------
base = analyse(BASE)
c, A, b = base["c"], base["A"], base["b"]
x, z = base["x"], base["z"]
assert np.allclose(x, [450, 550]) and abs(z - 110500) < TOL
assert np.allclose(base["shadow"], [70, 0, 0, 90, 0])
print("=== BASELINE ===")
print("x* =", x, " z* =", z, "| binding:", base["binding"], "| unique:", base["unique"])

# ----------------------------------------------------------------------------
# 4. Scenario loop: LP, policies, certificates, greedy, utilization
# ----------------------------------------------------------------------------
R = {}  # per-scenario results
for sid, desc, ch in SCEN:
    P = {**BASE, **ch}
    r = analyse(P)
    cP, AP, bP = r["c"], r["A"], r["b"]
    dres = solve_dual(P)
    pol = policies(P)
    xg = greedy(P)
    rec = dict(
        desc=desc, change=ch, P=P, r=r,
        x=r["x"], z=r["z"], dz=r["z"] - z,
        util=float(r["x"].sum() / P["C"]),
        served=float(r["x"].sum() / (P["D1"] + P["D2"])),
        # certificate pieces
        viol=violation(P, r["x"]),
        dual_val=float(dres.fun),
        gap=float(dres.fun - r["z"]),
        cs=float(np.max(np.abs(dres.x * r["slack"]))),
        dual_match=bool(np.allclose(dres.x, r["shadow"], atol=1e-7)),
        greedy_z=float(cP @ xg),
        greedy_diff=float(abs(cP @ xg - r["z"])),
    )
    # sanity checks (these are the claims the report will make)
    assert abs(rec["gap"]) < 1e-6, (sid, rec["gap"])             # strong duality
    assert rec["cs"] < 1e-6, (sid, rec["cs"])                    # complementary slackness
    assert rec["greedy_diff"] < 1e-6, (sid, rec["greedy_diff"])  # greedy == LP
    assert rec["viol"] < 1e-7
    # policies
    for key, xv in pol.items():
        v = violation(P, xv)
        rec[key] = dict(x=xv, viol=v, feasible=bool(v < 1e-9), z=float(cP @ xv))
        rec[key]["gap"] = (r["z"] - rec[key]["z"]) if rec[key]["feasible"] else None
        rec[key]["gap_pct"] = (100 * rec[key]["gap"] / r["z"]) if rec[key]["feasible"] else None
    R[sid] = rec
    print(sid, desc.replace("$", ""), np.round(r["x"], 2), round(r["z"], 2),
          "| util %.1f%%" % (100 * rec["util"]), "| binding:", r["binding"], "| unique:", r["unique"],
          "| prop feasible:", rec["proportional"]["feasible"])

# claims the report relies on
assert R["S2"]["proportional"]["feasible"] is False      # proportional breaks when C=1200
assert all(R[s]["proportional"]["feasible"] for s in R if s != "S2")
assert abs(R["S0"]["proportional"]["gap"] - 5282.608695652176) < 1e-6
# shadow-price checks (profit change = shadow price x parameter change)
assert abs(R["S1"]["z"] - (z - 70 * 200)) < TOL
assert abs(R["S5"]["z"] - (z + 90 * 150)) < TOL
assert abs(R["S4"]["z"] - (z - 90 * 50)) < TOL
assert not R["S6"]["r"]["unique"] and R["S6"]["r"]["x1_range"] == (300.0, 450.0)

# ----------------------------------------------------------------------------
# 4b. Checks of the closed-form statements used in the sensitivity section
# ----------------------------------------------------------------------------
print("\n=== SENSITIVITY CLAIMS (closed forms vs solver) ===")


def regime_C(Cv):
    """Predicted (x1, x2, z, shadow price of C) for the baseline instance."""
    if Cv <= 600:
        return (Cv - 150.0, 150.0, 160.0 * Cv - 13500.0, 160.0)
    if Cv <= 1150:
        return (450.0, Cv - 450.0, 70.0 * Cv + 40500.0, 70.0)
    return (450.0, 700.0, 121000.0, 0.0)


# (a) allocation and profit in each capacity regime (primal optimum is unique everywhere here)
for Cv in [350.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1150.0, 1200.0, 1300.0]:
    rr = analyse({**BASE, "C": Cv})
    x1p, x2p, zp, shp = regime_C(Cv)
    assert rr["unique"], Cv
    assert np.allclose(rr["x"], [x1p, x2p], atol=1e-6), (Cv, rr["x"], (x1p, x2p))
    assert abs(rr["z"] - zp) < 1e-6, (Cv, rr["z"], zp)
    print(f"C={Cv:6.0f}  x*=({rr['x'][0]:6.1f},{rr['x'][1]:6.1f})  z*={rr['z']:9.1f}  matches regime formula")
# shadow price of C at points that are not breakpoints (the dual is unique there)
for Cv, sh in [(400.0, 160.0), (500.0, 160.0), (800.0, 70.0), (1000.0, 70.0), (1100.0, 70.0), (1200.0, 0.0), (1300.0, 0.0)]:
    assert abs(analyse({**BASE, "C": Cv})["shadow"][0] - sh) < 1e-7, (Cv, sh)
print("shadow price of C = 160 / 70 / 0 in the three regimes: OK")
# at the breakpoints three constraints are active (degenerate vertex)
for Cv, names in [(600.0, {"cap", "D1", "L2"}), (1150.0, {"cap", "D1", "D2"})]:
    assert set(analyse({**BASE, "C": Cv})["binding"]) == names, (Cv,)
print("breakpoints C=600 and C=1150: three active constraints (degenerate vertex): OK")
for D1v, names in [(300.0, {"cap", "D1", "D2"}), (850.0, {"cap", "D1", "L2"})]:
    assert set(analyse({**BASE, "D1": D1v})["binding"]) == names, (D1v,)
print("end points D1=300 and D1=850: three active constraints (degenerate vertex): OK")

# (b) margin regimes: c1 >= c2 -> (450,550); c1 < c2 -> (300,700); tie -> segment x1 in [300,450]
for c1v in [40.0, 50.0, 60.0, 68.0, 70.0, 72.0, 100.0, 160.0, 240.0]:
    rr = analyse({**BASE, "k1": BASE["p1"] - c1v})
    if c1v > 70:
        assert rr["unique"] and np.allclose(rr["x"], [450, 550]) and abs(rr["z"] - (450 * c1v + 38500)) < 1e-6
    elif c1v < 70:
        assert rr["unique"] and np.allclose(rr["x"], [300, 700]) and abs(rr["z"] - (300 * c1v + 49000)) < 1e-6
    else:
        assert (not rr["unique"]) and rr["x1_range"] == (300.0, 450.0) and abs(rr["z"] - 70000) < 1e-6
    print(f"c1={c1v:5.0f}  x*=({rr['x'][0]:6.1f},{rr['x'][1]:6.1f})  z*={rr['z']:9.1f}  unique={rr['unique']}")
# regret of keeping (450,550) when c1 = 68: 150 * (c2 - c1) = 300 MXN/month
r68 = analyse({**BASE, "k1": BASE["p1"] - 68.0})
loss = r68["z"] - float(r68["c"] @ np.array([450.0, 550.0]))
assert abs(loss - 150 * (70 - 68)) < 1e-6
print(f"regret of keeping (450,550) at c1=68: {loss:.1f} MXN/month = {100 * loss / r68['z']:.2f}% of z*")

# (c) dual-based predictions of Delta z versus observed (table in the report)
PRED = {"S1": 70 * (-200), "S2": 70 * 150 + 0 * 50, "S5": 90 * 150, "S3": 0, "S4": -90 * (600 - 550)}
for sid, pz in PRED.items():
    assert abs(R[sid]["dz"] - pz) < 1e-6, (sid, R[sid]["dz"], pz)
    print(f"{sid}: predicted dz = {pz:9.1f} | observed dz = {R[sid]['dz']:9.1f}")
print("all sensitivity claims verified")

# --- Table: scenario results -------------------------------------------------
rows = []
for sid in R:
    rec = R[sid]
    r = rec["r"]
    bind = ", ".join(LABEL[n] for n in r["binding"])
    if r["unique"]:
        xs = f"{tex_num(rec['x'][0])} & {tex_num(rec['x'][1])}"
        uq = "yes"
    else:
        lo, hi = r["x1_range"]
        xs = f"{tex_num(rec['x'][0])}$^{{*}}$ & {tex_num(rec['x'][1])}$^{{*}}$"
        uq = f"no: $x_1\\in[{lo:.0f},{hi:.0f}]$"
    rows.append(f"{sid} & {rec['desc']} & {xs} & {tex_num(rec['z'])} & {tex_delta(rec['dz'])} & "
                f"{bind} & {100 * rec['util']:.1f} & {uq}")
write_table("a3_scen.tex",
            "ID & Change & $x_1^*$ & $x_2^*$ & $z^*$ & $\\Delta z$ & Binding & Util.\\ [\\%] & Unique?",
            rows, "llrrrrllc")

# --- Table: LP vs policies per scenario ------------------------------------------
rows = []
for sid in R:
    rec = R[sid]
    m, p = rec["min_sla"], rec["proportional"]
    pz = tex_num(p["z"], 1) if p["feasible"] else "infeasible"
    pg = f"{p['gap_pct']:.2f}" if p["feasible"] else "--"
    rows.append(f"{sid} & {tex_num(rec['z'])} & {tex_num(m['z'])} & {m['gap_pct']:.2f} & "
                f"{pz} & {pg} & {p['viol']:.1f}")
write_table("a3_policy.tex",
            "ID & LP $z^*$ & Min-SLA $z$ & Gap [\\%] & Proportional $z$ & Gap [\\%] & "
            "Prop.\\ viol.\\ [Mbps]",
            rows, "lrrrrrr")

# --- Table: certificates per scenario ---------------------------------------------
rows = []
for sid in R:
    rec = R[sid]
    status = "yes, unique" if rec["r"]["unique"] else "yes, alt.\\ optima"
    rows.append(f"{sid} & {rec['viol']:.0e} & {tex_num(rec['dual_val'])} & {rec['gap']:.0e} & "
                f"{rec['cs']:.0e} & {rec['greedy_diff']:.0e} & {status}")
write_table("a3_cert.tex",
            "ID & Primal viol.\\ & Dual value & Gap & Compl.\\ slack. & $|z_{\\mathrm{LP}}-z_{\\mathrm{greedy}}|$ & "
            "Certificate holds?",
            rows, "lrrrrrl")

# ----------------------------------------------------------------------------
# 5. Solver configurations: dual simplex vs interior point
# ----------------------------------------------------------------------------
def median_time_ms(P, method, reps=N_REPS):
    # presolve is switched off so that iteration counts reflect the algorithm itself
    # (with presolve HiGHS solves these 2-variable LPs before iterating: 0-1 iterations)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        solve(P, method=method, presolve=False)
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


solver_json = {}
rows = []
for sid in R:
    P = R[sid]["P"]
    cP = R[sid]["r"]["c"]
    out = {}
    for m in ("highs-ds", "highs-ipm"):
        res_m = solve(P, method=m, presolve=False)
        assert res_m.status == 0
        out[m] = dict(z=float(cP @ res_m.x), x=list(map(float, res_m.x)),
                      nit=int(res_m.nit), ms=median_time_ms(P, m))
    dz_cfg = abs(out["highs-ds"]["z"] - out["highs-ipm"]["z"])
    assert dz_cfg < 1e-4, (sid, dz_cfg)  # both configurations reach the same optimal value
    solver_json[sid] = dict(out, abs_diff_z=dz_cfg)
    rows.append(f"{sid} & {tex_num(out['highs-ds']['z'])} & {out['highs-ds']['nit']} & "
                f"{out['highs-ds']['ms']:.2f} & {tex_num(out['highs-ipm']['z'])} & "
                f"{out['highs-ipm']['nit']} & {out['highs-ipm']['ms']:.2f} & {dz_cfg:.0e}")
    print(sid, "ds:", out["highs-ds"]["nit"], "it,", round(out["highs-ds"]["ms"], 2), "ms |",
          "ipm:", out["highs-ipm"]["nit"], "it,", round(out["highs-ipm"]["ms"], 2), "ms")
write_table("a3_solver.tex",
            "ID & DS $z^*$ & DS it. & DS [ms] & IPM $z^*$ & IPM it. & IPM [ms] & $|\\Delta z|$",
            rows, "lrrrrrrr")

# ----------------------------------------------------------------------------
# 6. Validity ranges of the shadow prices (numerical, around the baseline)
# ----------------------------------------------------------------------------
def linear_range(param, grid, sh):
    """Largest interval around the baseline where z(param) = z0 + sh*(param - base)."""
    base_val = BASE[param]
    zs = {v: z_fast({**BASE, param: float(v)}) for v in grid}

    def ok(v):
        zv = zs[v]
        return zv is not None and abs(zv - (z + sh * (v - base_val))) < 1e-6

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


cap_lo, cap_hi = linear_range("C", [float(v) for v in range(350, 1501)], 70.0)
d1_lo, d1_hi = linear_range("D1", [float(v) for v in range(200, 1001)], 90.0)
print("shadow price of C (70) valid for C in [%g, %g]" % (cap_lo, cap_hi))
print("shadow price of D1 (90) valid for D1 in [%g, %g]" % (d1_lo, d1_hi))
assert (cap_lo, cap_hi) == (600.0, 1150.0)
assert (d1_lo, d1_hi) == (300.0, 850.0)

# critical margin: the baseline vertex is optimal iff c1 >= c2 (here c2 = 70)
c2 = BASE["p2"] - BASE["k2"]
r_in = analyse({**BASE, "k1": 168.0})    # c1 = 72
r_out = analyse({**BASE, "k1": 172.0})   # c1 = 68
assert np.allclose(r_in["x"], [450, 550]) and np.allclose(r_out["x"], [300, 700])
rows = [
    f"Capacity $C$ & 70 & {cap_lo:.0f}--{cap_hi:.0f} Mbps & MXN/Mbps/month",
    f"Real-time demand $D_1$ & 90 & {d1_lo:.0f}--{d1_hi:.0f} Mbps & MXN/Mbps/month",
    f"Margin $c_1$ (decision stable) & -- & $c_1\\ge c_2={c2:.0f}$ & MXN/Mbps/month",
]
write_table("a3_ranges.tex", "Parameter & Shadow price & Valid range & Unit", rows, "lrll")

# ----------------------------------------------------------------------------
# 7. Margin sweep (decision jump) and capacity sweep (policies)
# ----------------------------------------------------------------------------
c1_grid = np.arange(40, 241, 2.0)  # c1 = p1 - k1 with p1 = 240
sw_x1, sw_z = [], []
for c1v in c1_grid:
    rr = analyse({**BASE, "k1": BASE["p1"] - float(c1v)})
    sw_x1.append(float(rr["x"][0]))
    sw_z.append(rr["z"])

Cs = np.arange(350, 1301, 5.0)
z_lp, z_min, z_prop = [], [], []
for Cv in Cs:
    P = {**BASE, "C": float(Cv)}
    rr = analyse(P)
    pol = policies(P)
    z_lp.append(rr["z"])
    z_min.append(float(rr["c"] @ pol["min_sla"]))
    xp = pol["proportional"]
    z_prop.append(float(rr["c"] @ xp) if violation(P, xp) < 1e-9 else np.nan)
z_lp, z_min, z_prop = map(np.array, (z_lp, z_min, z_prop))
infeas_C = Cs[np.isnan(z_prop)]
# contiguous infeasible capacity segments of the proportional share (grid step 5 Mbps)
segments, seg = [], None
for Cv, bad in zip(Cs, np.isnan(z_prop)):
    if bad and seg is None:
        seg = [float(Cv), float(Cv)]
    elif bad:
        seg[1] = float(Cv)
    elif seg is not None:
        segments.append(seg)
        seg = None
if seg is not None:
    segments.append(seg)
print("proportional share infeasible on C segments (grid 5 Mbps):", segments)
# analytic check: x1 = C*D1/(D1+D2) must lie in [L1, D1]; x2 = C*D2/(D1+D2) in [L2, D2]
Dsum = BASE["D1"] + BASE["D2"]
C_lo = max(BASE["L1"] * Dsum / BASE["D1"], BASE["L2"] * Dsum / BASE["D2"])  # SLA minimums
C_hi = min(BASE["D1"] * Dsum / BASE["D1"], BASE["D2"] * Dsum / BASE["D2"])  # demand limits
print("analytic feasibility window of the proportional share: C in [%.1f, %.1f]" % (C_lo, C_hi))
assert abs(C_hi - 1150.0) < 1e-9

# ----------------------------------------------------------------------------
# 8. Illustrative extension: utilization headroom x1 + x2 <= rho * C
# ----------------------------------------------------------------------------
rows, rho_json = [], {}
for rho in (1.00, 0.95, 0.90, 0.80):
    rr = analyse({**BASE, "C": rho * BASE["C"]})
    dz = rr["z"] - z
    rows.append(f"{rho:.2f} & {rho * BASE['C']:.0f} & {tex_num(rr['x'][0])} & {tex_num(rr['x'][1])} & "
                f"{tex_num(rr['z'])} & {tex_delta(dz)}")
    rho_json[f"{rho:.2f}"] = dict(Ceff=rho * BASE["C"], x=list(map(float, rr["x"])), z=rr["z"], dz=dz)
write_table("a3_rho.tex",
            "$\\rho$ & $\\rho C$ [Mbps] & $x_1^*$ & $x_2^*$ & $z^*$ & $\\Delta z$ vs.\\ $\\rho=1$",
            rows, "rrrrrr")

# ----------------------------------------------------------------------------
# 9. Figures
# ----------------------------------------------------------------------------
BLUE, ORANGE, GREY, RED, GREEN = "#1f77b4", "#d95f02", "#666666", "#b2182b", "#2a9d3f"

# Figure 1: profit vs capacity, LP vs policies
fig, ax = plt.subplots(figsize=(6.6, 4.2))
ax.plot(Cs, z_lp, color=BLUE, lw=2.2, label="LP optimum")
ax.plot(Cs, z_prop, color=ORANGE, lw=1.8, ls="--", label="Demand-proportional share")
ax.plot(Cs, z_min, color=GREEN, lw=1.8, ls="-.", label="Minimum-SLA provisioning")
if len(infeas_C):
    # shade the capacity ranges where the proportional share violates a constraint
    mask = np.isnan(z_prop)
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = Cs[i]
        if (not m or i == len(mask) - 1) and start is not None:
            end = Cs[i] if not m else Cs[i]
            ax.axvspan(start, end, color=GREY, alpha=0.12, lw=0)
            start = None
    ax.text(430, 100000, "proportional\ninfeasible", fontsize=8, color=GREY, ha="center")
    ax.text(1228, 100000, "proportional\ninfeasible", fontsize=8, color=GREY, ha="center")
ax.plot([BASE["C"]], [z], "o", color=RED, zorder=5)
ax.annotate("baseline $C=1000$", xy=(BASE["C"], z), xytext=(900, 72000), fontsize=8, color=RED,
            arrowprops=dict(arrowstyle="-", color=RED))
for bp in (600, 1150):
    ax.axvline(bp, color=GREY, ls=":", lw=1)
ax.set_ylim(30000, 128000)
ax.text(603, 32500, "$C=600$", fontsize=8, color=GREY)
ax.text(1153, 32500, "$C=1150$", fontsize=8, color=GREY)
ax.set_xlabel("Link capacity $C$ [Mbps]")
ax.set_ylabel("Profit [MXN/month]")
ax.set_title("Profit versus capacity: LP and baseline policies", fontsize=10)
ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
fig.tight_layout()
fig.savefig(HERE / "figs" / "fig_a3_capacity.pdf")
plt.close(fig)

# Figure 2: decision jump as the real-time margin changes
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.4))
a1.plot(c1_grid, sw_x1, color=ORANGE, lw=2, marker="o", ms=2.5)
a1.axvline(c2, color=GREY, ls=":", lw=1)
a1.text(c2 + 3, 330, "$c_1=c_2=70$", fontsize=8, color=GREY)
a1.set_xlabel("Real-time margin $c_1$ [MXN/Mbps/month]")
a1.set_ylabel("$x_1^*$ [Mbps]")
a1.set_title("Decision (HiGHS vertex)", fontsize=10)
a2.plot(c1_grid, sw_z, color=BLUE, lw=2)
a2.axvline(c2, color=GREY, ls=":", lw=1)
a2.set_xlabel("Real-time margin $c_1$ [MXN/Mbps/month]")
a2.set_ylabel("$z^*$ [MXN/month]")
a2.set_title("Optimal profit (continuous)", fontsize=10)
fig.tight_layout()
fig.savefig(HERE / "figs" / "fig_a3_margin.pdf")
plt.close(fig)

# ----------------------------------------------------------------------------
# 10. Dump results
# ----------------------------------------------------------------------------
env = dict(python=platform.python_version(), scipy=scipy.__version__, numpy=np.__version__,
           matplotlib=matplotlib.__version__, platform=platform.platform(),
           solver="HiGHS via scipy.optimize.linprog", timing_reps=N_REPS)


def _clean(rec):
    out = dict(change=rec["change"], x1=float(rec["x"][0]), x2=float(rec["x"][1]), z=rec["z"],
               dz=rec["dz"], binding=rec["r"]["binding"], unique=rec["r"]["unique"],
               utilization=rec["util"], demand_served=rec["served"],
               primal_violation=rec["viol"], dual_value=rec["dual_val"], duality_gap=rec["gap"],
               complementary_slackness=rec["cs"], greedy_abs_diff=rec["greedy_diff"],
               shadow_prices=dict(zip(CNAMES, map(float, rec["r"]["shadow"]))))
    for key in ("min_sla", "proportional"):
        p = rec[key]
        out[key] = dict(x=list(map(float, p["x"])), z=p["z"], feasible=p["feasible"],
                        violation=p["viol"], gap=p["gap"], gap_pct=p["gap_pct"])
    return out


json.dump(dict(base=BASE,
               scenarios={sid: _clean(R[sid]) for sid in R},
               solver_configs=solver_json,
               shadow_price_ranges=dict(C=[cap_lo, cap_hi], D1=[d1_lo, d1_hi], c1_min=c2),
               proportional_infeasible_C_segments=segments,
               headroom_rho=rho_json,
               environment=env),
          open(HERE / "results_a3.json", "w"), indent=2)
print("environment:", env)
print("ALL CHECKS PASSED")
