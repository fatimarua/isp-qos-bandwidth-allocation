
#!/usr/bin/env python3
"""
Genera las gráficas exactas del paper y de las diapositivas 8 y 10:
  - figures/queue_delay_by_scenario.pdf  (Slide 8 - Izquierda)
  - figures/packet_loss_by_scenario.pdf  (Slide 8 - Derecha)
  - figures/profit_capacity.pdf          (Slide 10)
"""
from pathlib import Path
import math
import numpy as np
from scipy.optimize import linprog
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Crear carpeta figures/ en el directorio actual
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

BASE = dict(
    C=1000.0, L1=200.0, L2=150.0, D1=450.0, D2=700.0,
    p1=240.0, p2=100.0, k1=80.0, k2=30.0
)

SCENARIOS = [
    ("S0", "Baseline", {}),
    ("S1", "Capacity cut", {"C": 800.0}),
    ("S2", "Capacity upgrade", {"C": 1200.0}),
    ("S3", "Stricter real-time SLA", {"L1": 300.0}),
    ("S4", "Stricter bulk-data SLA", {"L2": 600.0}),
    ("S5", "Real-time demand growth", {"D1": 600.0}),
    ("S6", "Equal class margins", {"k1": 170.0}),
    ("S7", "Real-time margin below bulk", {"k1": 180.0}),
]

QUEUES = [
    dict(cls="Realtime", arrival_mbps=441.0, mean_packet_bytes=200.0,
         K_packets=160, delay_limit_ms=0.16, loss_limit=9e-4),
    dict(cls="Bulk data", arrival_mbps=539.0, mean_packet_bytes=1200.0,
         K_packets=160, delay_limit_ms=0.80, loss_limit=9e-4),
]


def margins(p):
    return np.array([p["p1"] - p["k1"], p["p2"] - p["k2"]], dtype=float)


def solve_lp(p, qos_lower=None):
    lo = np.array([p["L1"], p["L2"]], dtype=float)
    if qos_lower is not None:
        lo = np.maximum(lo, np.asarray(qos_lower, dtype=float))
    hi = np.array([p["D1"], p["D2"]], dtype=float)
    if np.any(lo > hi + 1e-10) or lo.sum() > p["C"] + 1e-10:
        return None
    c = margins(p)
    r = linprog(
        -c,
        A_ub=[[1.0, 1.0]],
        b_ub=[p["C"]],
        bounds=[(lo[0], hi[0]), (lo[1], hi[1])],
        method="highs",
    )
    if not r.success:
        return None
    x = np.asarray(r.x, dtype=float)
    return {"x": x, "z": float(c @ x)}


def mm1k_metrics(service_mbps, arrival_mbps, mean_packet_bytes, K):
    mu = service_mbps * 1e6 / (8.0 * mean_packet_bytes)
    lam = arrival_mbps * 1e6 / (8.0 * mean_packet_bytes)
    rho = lam / mu
    n = np.arange(K + 1, dtype=float)
    if abs(rho - 1.0) < 1e-12:
        probs = np.full(K + 1, 1.0 / (K + 1))
    else:
        logw = n * math.log(rho)
        logw -= float(np.max(logw))
        weights = np.exp(logw)
        probs = weights / weights.sum()

    p_block = float(probs[-1])
    L = float(np.dot(n, probs))
    lambda_eff = lam * (1.0 - p_block)
    W_seconds = L / lambda_eff
    return {
        "delay_ms": W_seconds * 1e3,
        "loss_probability": p_block,
    }


def qos_feasible_metrics(service_mbps, q):
    m = mm1k_metrics(service_mbps, q["arrival_mbps"], q["mean_packet_bytes"], q["K_packets"])
    return (
        m["delay_ms"] <= q["delay_limit_ms"] + 1e-10
        and m["loss_probability"] <= q["loss_limit"] + 1e-12
    )


def minimum_service_rate(q):
    lo = 1e-6
    hi = max(2.0 * q["arrival_mbps"], 1.0)
    while not qos_feasible_metrics(hi, q):
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if qos_feasible_metrics(mid, q):
            hi = mid
        else:
            lo = mid
    return hi


# 1. Calcular reservas mínimas QoS (q1, q2)
qmins = [minimum_service_rate(q) for q in QUEUES]

# 2. Evaluar métricas de cola para las soluciones del PL económico (S0-S7)
queue_rows = []
for sid, name, changes in SCENARIOS:
    p = {**BASE, **changes}
    lp = solve_lp(p)
    for i, q in enumerate(QUEUES):
        met = mm1k_metrics(lp["x"][i], q["arrival_mbps"], q["mean_packet_bytes"], q["K_packets"])
        queue_rows.append({
            "scenario": sid,
            "class": q["cls"],
            "mean_queue_system_delay_ms": met["delay_ms"],
            "packet_loss_probability": met["loss_probability"],
        })

# 3. Barrido de capacidad para la figura de la Slide 10
capacity_rows = []
for C in range(350, 1301, 5):
    p = {**BASE, "C": float(C)}
    a = solve_lp(p)
    b = solve_lp(p, qmins)
    capacity_rows.append({
        "C_mbps": C,
        "baseline_profit": None if a is None else a["z"],
        "qos_profit": None if b is None else b["z"],
    })

# --- FIGURA SLIDE 10: profit_capacity.pdf ---
plt.figure(figsize=(7.2, 4.2))
xx = [r["C_mbps"] for r in capacity_rows]
y1 = [np.nan if r["baseline_profit"] is None else r["baseline_profit"] for r in capacity_rows]
y2 = [np.nan if r["qos_profit"] is None else r["qos_profit"] for r in capacity_rows]
plt.plot(xx, y1, label="Original LP", linewidth=2.2)
plt.plot(xx, y2, label="QoS-aware LP", linewidth=2.2, linestyle="--")
plt.axvline(sum(qmins), linewidth=1.1, linestyle=":", label=f"QoS minimum capacity = {sum(qmins):.1f} Mbps")
plt.axvline(1000, color="grey", linewidth=1, linestyle="-.", label="Baseline capacity")
plt.xlabel("Shared-link capacity C (Mbps)")
plt.ylabel("Optimal profit (MXN/month)")
plt.title("Profit-capacity comparison")
plt.grid(alpha=0.25)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "profit_capacity.pdf")
plt.close()

# --- FIGURA SLIDE 8 (IZQ): queue_delay_by_scenario.pdf ---
fig, axs = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
for cls, ax, limit in [
    ("Realtime", axs[0], QUEUES[0]["delay_limit_ms"]),
    ("Bulk data", axs[1], QUEUES[1]["delay_limit_ms"]),
]:
    rr = [r for r in queue_rows if r["class"] == cls]
    ax.bar([r["scenario"] for r in rr], [r["mean_queue_system_delay_ms"] for r in rr])
    ax.axhline(limit, color="red", linestyle="--", linewidth=1, label=f"Queue-delay budget = {limit:g} ms")
    ax.set_ylabel("Mean delay (ms)")
    ax.set_title(cls)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
axs[-1].set_xlabel("Assessment III scenario")
fig.tight_layout()
fig.savefig(FIG / "queue_delay_by_scenario.pdf")
plt.close(fig)

# --- FIGURA SLIDE 8 (DER): packet_loss_by_scenario.pdf ---
fig, axs = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
for cls, ax in [("Realtime", axs[0]), ("Bulk data", axs[1])]:
    rr = [r for r in queue_rows if r["class"] == cls]
    vals = [max(r["packet_loss_probability"], 1e-12) for r in rr]
    ax.bar([r["scenario"] for r in rr], vals)
    ax.axhline(QUEUES[0]["loss_limit"], color="red", linestyle="--", linewidth=1, label="Packet-loss limit = 0.0009")
    ax.set_yscale("log")
    ax.set_ylabel("Packet-loss probability")
    ax.set_title(cls)
    ax.grid(axis="y", which="both", alpha=0.2)
    ax.legend(fontsize=8)
axs[-1].set_xlabel("Assessment III scenario")
fig.tight_layout()
fig.savefig(FIG / "packet_loss_by_scenario.pdf")
plt.close(fig)

print("Listo. PDFs generados en ./figures/")