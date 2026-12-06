# Bandwidth allocation: Model 1 (baseline) and Model 2 (QoS-aware)

Técnicas de Optimización, UDLAP. Final project, Model 2 implementation.

## Files

| File | Role | Touched? |
|---|---|---|
| `solve_bandwidth_a3.py` | Assessment III script (Model 1, S0-S7) | **No**, identical to the version you sent |
| `results_a3.json` | Model 1 results of record | **No**, your original macOS run (Python 3.14.8) |
| `reference/results_a3_user_macOS_py3.14.8.json` | Copy of the same original | - |
| `reference/results_a3_rerun_linux_py3.13.18.json` | My rerun of the original script here | Differs only in timings and environment |
| `solve_bandwidth_qos.py` | Model 2 (separate LP), comparison, 16 checks | New |
| `validate_queues_sim.py` | Queue simulation of the closed-form formulas | New |
| `reference/solve_bandwidth_qos_as_found.py` | Copy of the `qos` script as it was found before I added T14-T16 | Provenance record |
| `results_qos.json`, `results_sim.json`, `tables/qos_*.md/.csv`, `figs/fig_qos_capacity_cost.pdf` | Outputs | Generated |

## Reproduce

```
python3 solve_bandwidth_a3.py        # optional: Model 1 (rewrites results_a3.json with your machine's timings)
python3 solve_bandwidth_qos.py       # Model 2, S0-S7, sweeps, 16 checks  (a few seconds)
python3 validate_queues_sim.py       # simulation, fixed seed 20261125     (about 1 minute)
```

`solve_bandwidth_qos.py` reads the baseline instance, the scenario list and all Model 1 values from
`results_a3.json`; it does not re-implement Model 1. Needs numpy, scipy, matplotlib (no network).

## Model 2

Variables x_i (committed rate) and s_i (reserved capacity), in Mbps. Linear program:

    max c1 x1 + c2 x2
    s.t. s1 + s2 <= C;  L_i <= x_i <= D_i
         s_i >= x_i + h_i,   h_i = ell ln(1/epsT_i) / d_i          (M/M/1 delay tail)
         s_i >= x_i / rho_i, rho_i = root of P_B(rho, K_i) = epsL_i  (M/M/1/K blocking)

With h_i = 0 and rho_i = 1 it is exactly Model 1 (test T2).

## Where every QoS number comes from

| Parameter | Value | Provenance |
|---|---|---|
| Baseline instance C, L, D, p, k | as in Assessment III | Inherited synthetic |
| Packet size ell | 1500 B = 0.012 Mbit | Ethernet MTU convention |
| Class 1 loss target | 1e-3 | **Verified**: ITU-T Y.1541 (12/2011) Table 1, IPLR for classes 0-4 is 1e-3 |
| Class 1 delay threshold d1 | 20 ms, tail 1% | **Assumption**: a per-link share of the 100 ms class-0 end-to-end IPTD. Y.1541 IPTD is a mean end-to-end objective, not a per-link tail |
| Class 2 delay threshold d2 | 1 s, tail 5% | d2 from Y.1541 class 4 IPTD (1 s); the 5% tail is an assumption |
| Class 2 loss target | 1e-2 (QOS0), 1e-3 (QOS_Y) | QOS0 is looser than any specified class (assumption); QOS_Y follows Y.1541 class 4 |
| Buffers K1 = 50, K2 = 500 packets | - | **Synthetic design choice**; swept in the sensitivity analysis |
| Poisson arrivals, exponential sizes | - | Modeling assumption; stress-tested in E6 |

No QoS value here is a measurement of a real network.

## Verification tests

`solve_bandwidth_qos.py`: T1 baseline reproduces Tables 5-6 of the report; T2 reduction to Model 1;
T3/T3b closed-form feasibility vs HiGHS; T4 primal feasibility, separately solved dual, zero gap,
complementary slackness; T5 independent 1-D scan + golden section; T6 targets met at the optimum;
T7 QoS cannot raise profit; T8 dual simplex vs interior point; T9 formula unit tests; T10 dual vs
finite differences; T11 dual predictions only inside validity ranges; T13 monotone sweeps;
T14 closed-form shadow prices; T15 decision flip at c1* = c2/rho1; T16 stricter-target sensitivity.

`validate_queues_sim.py`: E1-E2 blocking vs P_B, E3 M/M/1 tail, E4 finite buffer is conservative.

## Not verified / limits

- The simulation cannot resolve the class-2 delay tail at rho2 = 0.99993; formula (1) is validated at rho = 0.8 and 0.9 only.
- Poisson arrivals understate loss for bursty traffic (E6): at interarrival SCV 4 the class-1 blocking is 15x the target.
- Model 2 partitions capacity per class and gives up statistical multiplexing between classes.
- Kleinrock section numbers for M/M/1/K and the Cobham priority formula were not checked (Formulation B not implemented).
- Versions below are from this Linux session; your original Model 1 run used Python 3.14.8 / NumPy 2.5.5. Rerun on your machine before reporting versions.

## Versions of this session

Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, HiGHS 1.12.0 (via `scipy.optimize.linprog`), Matplotlib 3.11.2.
