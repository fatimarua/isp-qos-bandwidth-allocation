#!/usr/bin/env python3
"""
Independent validation of the queueing formulas behind Model 2 (discrete-event simulation).

solve_bandwidth_qos.py DERIVES the LP constants (h_i, rho_i) from closed-form M/M/1 and
M/M/1/K results. This script checks those closed forms by simulation, at the operating point
that Model 2 actually selects (read from results_qos.json), so the LP is not graded only
against its own formulas.

What it checks (all queue-model results; none of it is a network measurement):
  E1  blocking of class 1 at (rho1, K1)            vs P_B closed form
  E2  blocking of class 2 at (rho2, K2)            vs P_B closed form
  E3  M/M/1 sojourn tail P(T>t)=exp(-(1-rho)t)      at moderate loads (the delay formula)
  E4  finite-buffer accepted-packet delay at the class-1 point (is formula (1) conservative?)
  E5  the Model 1 optimum served with s_i = x_i      (QoS performance of the QoS-blind plan)
  E6  bursty (hyperexponential) arrivals at the Model 2 point  (where the Poisson assumption fails)

Limit (stated, not hidden): at the class-2 optimum rho2 = 0.99993 the delay tail cannot be
resolved by simulation (relaxation time ~ 1/(1-rho)^2 ~ 2e8 service times), so the delay
formula is validated at moderate loads (E3) and relied on analytically at rho2.

Usage: python3 validate_queues_sim.py      (needs results_qos.json from solve_bandwidth_qos.py)
Time units: one mean service time = 1 (mu = 1); arrival rate = rho.
"""
import json
import math
import platform
import sys
from collections import deque
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

HERE = Path(__file__).resolve().parent
src = HERE / "results_qos.json"
if not src.exists():
    sys.exit("results_qos.json not found: run solve_bandwidth_qos.py first.")
Q = json.load(open(src))
QP = Q["qos_parameters"]
S0 = Q["scenarios"]["S0"]
ELL, D, EPST, K, EPSL = QP["ell"], QP["d"], QP["epsT"], QP["K"], QP["epsL"]
SEED, REPS, N, WARM = 20261125, 8, 400_000, 100_000


def pb(rho, k):
    return 1.0 / (k + 1) if abs(rho - 1) < 1e-12 else (1 - rho) * rho ** k / (1 - rho ** (k + 1))


def interarrivals(rng, n, rho, scv):
    """Mean 1/rho. scv = 1: exponential (Poisson). scv > 1: balanced-means hyperexponential."""
    m = 1.0 / rho
    if scv <= 1.0:
        return rng.exponential(m, n)
    p = 0.5 * (1 + math.sqrt((scv - 1) / (scv + 1)))
    lam = np.where(rng.random(n) < p, 2 * p / m, 2 * (1 - p) / m)
    return rng.exponential(1.0, n) / lam


def run(rng, rho, k, n=N, warm=WARM, scv=1.0):
    """FIFO single server, Exp(1) service, buffer k packets in system (None = infinite).
    Returns (loss fraction, sojourn times of accepted packets) after the warm-up."""
    t_arr = np.cumsum(interarrivals(rng, n, rho, scv))
    svc = rng.exponential(1.0, n)
    lost = acc = 0
    soj = np.empty(n)
    ns = 0
    if k is None:
        w = 0.0
        prev = 0.0
        for i in range(n):
            w = max(0.0, w - (t_arr[i] - prev))
            prev = t_arr[i]
            if i >= warm:
                soj[ns] = w + svc[i]
                ns += 1
            w += svc[i]
        return 0.0, soj[:ns]
    dq = deque()
    last = 0.0
    for i in range(n):
        t = t_arr[i]
        while dq and dq[0] <= t:
            dq.popleft()
        if len(dq) >= k:
            if i >= warm:
                lost += 1
                acc += 1
            continue
        dep = (t if t > last else last) + svc[i]
        last = dep
        dq.append(dep)
        if i >= warm:
            acc += 1
            soj[ns] = dep - t
            ns += 1
    return lost / acc, soj[:ns]


def ci(vals):
    v = np.asarray(vals, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean()), float(h)


def reps_loss(rho, k, scv=1.0, seed_off=0, n=N, warm=WARM):
    out = []
    for r in range(REPS):
        rng = np.random.default_rng(SEED + 1000 * seed_off + r)
        out.append(run(rng, rho, k, n=n, warm=warm, scv=scv)[0])
    return ci(out)


# class 2 (rho ~ 1, K = 500) mixes slowly (relaxation ~ K^2 service times): longer runs are needed
N2, WARM2 = 3_000_000, 500_000


res = {}
rho1, rho2 = S0["indicators"][0]["rho"], S0["indicators"][1]["rho"]
x1, x2 = S0["x"]
s1, s2 = S0["s"]
print(f"Model 2 operating point (S0): rho1={rho1:.6f} rho2={rho2:.6f} K={K}  "
      f"[{REPS} reps x {N:,} packets (class-2 blocking: {N2:,}), warm-up {WARM:,} ({WARM2:,}), seed {SEED}]")

# E1/E2: blocking at the operating points -------------------------------------------------------
for name, rho, k, tgt, off in (("E1 class 1", rho1, K[0], EPSL[0], 1), ("E2 class 2", rho2, K[1], EPSL[1], 2)):
    long_ = k > 100
    m, h = reps_loss(rho, k, seed_off=off, n=N2 if long_ else N, warm=WARM2 if long_ else WARM)
    f = pb(rho, k)
    ok = abs(m - f) <= h + 0.05 * f          # inside the 95% CI (+5% slack for finite-run bias)
    res[name] = dict(rho=rho, K=k, formula=f, sim=m, ci95=h, target=tgt, agrees=bool(ok))
    print(f"{name}: P_B formula {f:.3e} | sim {m:.3e} +/- {h:.1e} | target {tgt:g} | agrees: {ok}")

# E3: M/M/1 sojourn tail at moderate loads --------------------------------------------------------
res["E3"] = []
for rho in (0.8, 0.9):
    for eps in (0.05, 0.01):
        t = math.log(1 / eps) / (1 - rho)                  # P(T>t) = eps by the formula
        fr = []
        for r in range(REPS):
            rng = np.random.default_rng(SEED + 3000 + r)
            fr.append(float(np.mean(run(rng, rho, None)[1] > t)))
        m, h = ci(fr)
        ok = abs(m - eps) <= h + 0.05 * eps
        res["E3"].append(dict(rho=rho, t=t, formula=eps, sim=m, ci95=h, agrees=bool(ok)))
        print(f"E3 M/M/1 rho={rho}: P(T>{t:6.1f}) formula {eps:.3f} | sim {m:.4f} +/- {h:.4f} | agrees: {ok}")

# E4: finite buffer is conservative for the delay constraint -------------------------------------
t4 = math.log(1 / EPST[0]) / (1 - rho1)                    # infinite-buffer tail would be eps_T
fr, mean_t = [], []
for r in range(REPS):
    rng = np.random.default_rng(SEED + 4000 + r)
    _, so = run(rng, rho1, K[0])
    fr.append(float(np.mean(so > t4)))
    mean_t.append(float(so.mean()))
m, h = ci(fr)
mt, mth = ci(mean_t)
svc_ms = 1e3 * ELL / s1                                    # one mean service time of class 1 [ms]
res["E4"] = dict(t=t4, formula_infinite_buffer=EPST[0], sim_finite_buffer=m, ci95=h,
                 mean_sojourn_service_times=mt, mean_sojourn_formula_infinite=1 / (1 - rho1),
                 service_time_ms=svc_ms)
print(f"E4 class 1, K={K[0]}: P(T>{t4:.1f} service times) infinite-buffer formula {EPST[0]:.3f} | "
      f"finite-buffer sim {m:.2e} +/- {h:.1e} -> formula (1) is conservative: {m <= EPST[0]}")
print(f"   mean sojourn: sim {mt:.2f} +/- {mth:.2f} service times vs infinite-buffer {1 / (1 - rho1):.2f}"
      f"  (1 service time = {svc_ms * 1e3:.1f} microseconds)")

# E5: the Model 1 optimum served with s_i = x_i (rho = 1 in both queues) --------------------------
m1x = S0["model1_x"]
res["E5"] = {}
for i, off in ((0, 5), (1, 6)):
    long_ = K[i] > 100
    m, h = reps_loss(1.0, K[i], seed_off=off, n=N2 if long_ else N, warm=WARM2 if long_ else WARM)
    f = pb(1.0, K[i])
    res["E5"][f"class{i + 1}"] = dict(x=m1x[i], K=K[i], formula=f, sim=m, ci95=h, target=EPSL[i],
                                       meets_target=bool(m <= EPSL[i]))
    print(f"E5 Model 1 plan, class {i + 1} (x={m1x[i]:.0f} Mbps, s=x, rho=1, K={K[i]}): "
          f"P_B formula {f:.3e} | sim {m:.3e} +/- {h:.1e} | target {EPSL[i]:g} | meets: {m <= EPSL[i]}")

# E6: bursty arrivals at the Model 2 operating point ---------------------------------------------
res["E6"] = []
for scv in (1.0, 4.0, 10.0):
    m, h = reps_loss(rho1, K[0], scv=scv, seed_off=7)
    res["E6"].append(dict(scv=scv, sim_loss=m, ci95=h, target=EPSL[0], meets_target=bool(m <= EPSL[0])))
    print(f"E6 class 1 at Model 2 point, interarrival SCV={scv:>4}: P_B sim {m:.3e} +/- {h:.1e} "
          f"| target {EPSL[0]:g} | meets: {m <= EPSL[0]}")

# verdicts -----------------------------------------------------------------------------------------
checks = {
    "E1 blocking class 1 matches M/M/1/K formula": res["E1 class 1"]["agrees"],
    "E2 blocking class 2 matches M/M/1/K formula": res["E2 class 2"]["agrees"],
    "E3 M/M/1 sojourn tail matches exp(-(1-rho)t) at rho=0.8, 0.9": all(e["agrees"] for e in res["E3"]),
    "E4 finite-buffer delay tail <= infinite-buffer formula (conservative)": res["E4"]["sim_finite_buffer"] <= EPST[0],
}
for k_, v in checks.items():
    print(("PASS  " if v else "FAIL  ") + k_)
env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
           seed=SEED, reps=REPS, packets_per_rep=N, warmup=WARM, packets_per_rep_class2=N2, warmup_class2=WARM2)
json.dump(dict(results=res, checks=checks, environment=env), open(HERE / "results_sim.json", "w"), indent=2)
print("environment:", env)
if not all(checks.values()):
    sys.exit("SOME SIMULATION CHECKS FAILED")
print("ALL SIMULATION CHECKS PASSED")
