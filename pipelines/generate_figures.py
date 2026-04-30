#!/usr/bin/env python3
"""
pipelines/generate_figures.py — Paper-Ready Figures & Tables
=============================================================
Run AFTER pipelines/run_pipeline.py completes.
Usage: python pipelines/generate_figures.py

Reads: outputs/metrics.json, outputs/adversarial.json, outputs/latency.json
Writes to: outputs/figures/  and  outputs/tables/
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs"
FIG  = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
TBL  = OUT / "tables";  TBL.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.grid": True,
    "grid.alpha": 0.3, "figure.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.1,
})
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def _load(name):
    p = OUT / name
    if not p.exists():
        print(f"[WARN] {p} not found"); return None
    with open(p) as f:
        return json.load(f)


def pct(v): return float(v) * 100


# ── Import guard: skip all I/O when imported as a module ─────────────────
if __name__ != "__main__":
    raise SystemExit  # pragma: no cover — prevents all code below from running on import

# ─────────────────────────────────────────────────────────────────────────────
metrics = _load("metrics.json")
adv     = _load("adversarial.json")
lat     = _load("latency.json")

if metrics is None:
    print("[FATAL] outputs/metrics.json not found. Run run_pipeline.py first.")
    sys.exit(1)

te  = metrics["test"]
zd  = metrics["zero_day"]
tc  = metrics.get("test_calibrated", te)
cal = metrics.get("calibration", {})

# ─────────────────────────────────────────────────────────────────────────────
# TABLE 1: Main Performance
# ─────────────────────────────────────────────────────────────────────────────
print("Generating Table 1: Main Performance…")
tau_star = cal.get("recommended_tau", 0.5)
rows = [
    {"Split": "Test (τ=0.50)",
     "Precision": f"{pct(te['precision']):.2f}%", "Recall": f"{pct(te['recall']):.2f}%",
     "F1": f"{pct(te['f1']):.2f}%", "FPR": f"{pct(te['fpr']):.3f}%",
     "AUROC": f"{pct(te.get('auroc',0)):.2f}%", "AUPRC": f"{pct(te.get('auprc',0)):.2f}%",
     "N": te["n"]},
    {"Split": f"Test (τ*={tau_star:.3f})",
     "Precision": f"{pct(tc['precision']):.2f}%", "Recall": f"{pct(tc['recall']):.2f}%",
     "F1": f"{pct(tc['f1']):.2f}%", "FPR": f"{pct(tc['fpr']):.3f}%",
     "AUROC": f"{pct(tc.get('auroc',0)):.2f}%", "AUPRC": f"{pct(tc.get('auprc',0)):.2f}%",
     "N": tc["n"]},
    {"Split": "Zero-Day",
     "Precision": f"{pct(zd['precision']):.2f}%", "Recall": f"{pct(zd['recall']):.2f}%",
     "F1": f"{pct(zd['f1']):.2f}%", "FPR": f"{pct(zd['fpr']):.3f}%",
     "AUROC": f"{pct(zd.get('auroc',0)):.2f}%", "AUPRC": f"{pct(zd.get('auprc',0)):.2f}%",
     "N": zd["n"]},
]
pd.DataFrame(rows).to_csv(TBL / "table1_main_performance.csv", index=False)
print(f"  Saved → {TBL/'table1_main_performance.csv'}")

# ─────────────────────────────────────────────────────────────────────────────
# TABLE 2: 5G Slice Performance
# ─────────────────────────────────────────────────────────────────────────────
sl = metrics.get("slice_test", {})
if sl:
    print("Generating Table 2: Slice Performance…")
    srows = [{"Slice": s.upper(), "F1": f"{pct(m['f1']):.2f}%",
              "Precision": f"{pct(m['precision']):.2f}%",
              "Recall": f"{pct(m['recall']):.2f}%",
              "FPR": f"{pct(m['fpr']):.3f}%", "N": m["n"]}
             for s, m in sl.items()]
    pd.DataFrame(srows).to_csv(TBL / "table2_5g_slice_performance.csv", index=False)
    print(f"  Saved → {TBL/'table2_5g_slice_performance.csv'}")

# ─────────────────────────────────────────────────────────────────────────────
# TABLE 3: Latency
# ─────────────────────────────────────────────────────────────────────────────
if lat:
    print("Generating Table 3: Latency…")
    pd.DataFrame([
        {"Metric": "Mean",   "Latency (ms)": lat["mean_ms"]},
        {"Metric": "P50",    "Latency (ms)": lat["p50_ms"]},
        {"Metric": "P95",    "Latency (ms)": lat["p95_ms"]},
        {"Metric": "P99",    "Latency (ms)": lat["p99_ms"]},
        {"Metric": "Max",    "Latency (ms)": lat["max_ms"]},
        {"Metric": "Std",    "Latency (ms)": lat["std_ms"]},
        {"Metric": "SLA<10ms (P99)", "Latency (ms)": "PASS" if lat["sla_p99_pass"] else "FAIL"},
    ]).to_csv(TBL / "table3_latency_benchmark.csv", index=False)
    print(f"  Saved → {TBL/'table3_latency_benchmark.csv'}")

# ─────────────────────────────────────────────────────────────────────────────
# TABLE 4: Adversarial Robustness
# ─────────────────────────────────────────────────────────────────────────────
if adv:
    print("Generating Table 4: Adversarial…")
    arows = []
    for atk, rd in adv.items():
        for rate, m in rd.items():
            arows.append({"Attack": atk, "Rate": rate,
                          "F1": f"{pct(m['f1']):.2f}%",
                          "FPR": f"{pct(m['fpr']):.3f}%", "N": m["n"]})
    pd.DataFrame(arows).to_csv(TBL / "table4_adversarial_robustness.csv", index=False)
    print(f"  Saved → {TBL/'table4_adversarial_robustness.csv'}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1: Adversarial F1 vs Perturbation Rate
# ─────────────────────────────────────────────────────────────────────────────
if adv:
    print("Generating Figure 1: Adversarial robustness…")
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = ['o', 's', '^', 'D', 'v', '<']
    for i, (atk, rd) in enumerate(adv.items()):
        rates_sorted = sorted(rd.keys(), key=float)
        f1s = [pct(rd[r]["f1"]) for r in rates_sorted]
        ax.plot([float(r) for r in rates_sorted], f1s,
                marker=markers[i % 6], color=COLORS[i % len(COLORS)],
                label=atk.replace("_", " ").title(), linewidth=2, markersize=7)
    ax.set_xlabel("Perturbation Rate")
    ax.set_ylabel("F1 Score (%)")
    ax.set_title("Adversarial Robustness — F1 vs Perturbation Rate")
    ax.legend(fontsize=9, loc="lower left")
    ax.set_ylim(bottom=0)
    fig.savefig(FIG / "fig1_adversarial_robustness.png")
    plt.close(fig)
    print(f"  Saved → {FIG/'fig1_adversarial_robustness.png'}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2: Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────
print("Generating Figure 2: Confusion matrix…")
cm = np.array([[te["tn"], te["fp"]], [te["fn"], te["tp"]]])
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Legitimate", "Phishing"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Legitimate", "Phishing"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix — Test Set")
fig.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(FIG / "fig2_confusion_matrix.png")
plt.close(fig)
print(f"  Saved → {FIG/'fig2_confusion_matrix.png'}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3: Test vs Zero-Day Bar Chart
# ─────────────────────────────────────────────────────────────────────────────
print("Generating Figure 3: Test vs Zero-Day…")
metric_names = ["F1", "Precision", "Recall", "AUROC"]
te_vals = [pct(te["f1"]), pct(te["precision"]), pct(te["recall"]), pct(te.get("auroc", 0))]
zd_vals = [pct(zd["f1"]), pct(zd["precision"]), pct(zd["recall"]), pct(zd.get("auroc", 0))]
x, w = np.arange(len(metric_names)), 0.35
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - w/2, te_vals, w, label="Test Set",  color=COLORS[0], edgecolor="white")
ax.bar(x + w/2, zd_vals, w, label="Zero-Day",  color=COLORS[1], edgecolor="white")
ax.set_xticks(x); ax.set_xticklabels(metric_names)
ax.set_ylabel("Score (%)"); ax.set_title("EdgePhish-5G: Test vs Zero-Day Performance")
ax.legend(); ax.set_ylim(0, 108)
for i, (t, z) in enumerate(zip(te_vals, zd_vals)):
    ax.text(i - w/2, t + 0.5, f"{t:.1f}", ha="center", fontsize=9)
    ax.text(i + w/2, z + 0.5, f"{z:.1f}", ha="center", fontsize=9)
fig.savefig(FIG / "fig3_test_vs_zeroday.png")
plt.close(fig)
print(f"  Saved → {FIG/'fig3_test_vs_zeroday.png'}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4: 5G Slice Radar Chart
# ─────────────────────────────────────────────────────────────────────────────
if sl and len(sl) >= 2:
    print("Generating Figure 4: Slice radar…")
    slices_sorted = sorted(sl.keys())
    cats   = ["F1", "Precision", "Recall"]
    N      = len(cats)
    angles = [n / N * 2 * np.pi for n in range(N)] + [0]
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    for i, s in enumerate(slices_sorted):
        vals = [pct(sl[s]["f1"]), pct(sl[s]["precision"]), pct(sl[s]["recall"])] + \
               [pct(sl[s]["f1"])]
        ax.plot(angles, vals, "o-", linewidth=2, color=COLORS[i], label=s.upper())
        ax.fill(angles, vals, alpha=0.1, color=COLORS[i])
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(cats)
    ax.set_title("5G Slice Performance (Test)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.savefig(FIG / "fig4_slice_radar.png")
    plt.close(fig)
    print(f"  Saved → {FIG/'fig4_slice_radar.png'}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5: Calibration Curve
# ─────────────────────────────────────────────────────────────────────────────
cal_csv = OUT / "tables" / "calibration_threshold_sweep.csv"
if cal_csv.exists():
    print("Generating Figure 5: Calibration curve…")
    df_cal = pd.read_csv(cal_csv)
    tau_star = cal.get("recommended_tau", 0.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(df_cal["tau"], df_cal["f1"] * 100, color=COLORS[0], linewidth=2, label="F1 (%)")
    ax1.axvline(tau_star, color="red", linestyle="--", label=f"τ*={tau_star:.3f}")
    ax1.set_xlabel("Threshold τ"); ax1.set_ylabel("F1 (%)")
    ax1.set_title("F1 vs Decision Threshold"); ax1.legend()
    ax2.plot(df_cal["tau"], df_cal["fpr"] * 100, color=COLORS[1], linewidth=2, label="FPR (%)")
    ax2.axhline(cal.get("target_fpr", 0.007) * 100, color="green", linestyle="--", label="Target FPR")
    ax2.axvline(tau_star, color="red", linestyle="--", alpha=0.6)
    ax2.set_xlabel("Threshold τ"); ax2.set_ylabel("FPR (%)")
    ax2.set_title("FPR vs Decision Threshold"); ax2.legend()
    fig.suptitle("Platt Calibration — Threshold Search (§V-A)", fontsize=13)
    fig.savefig(FIG / "fig5_calibration_curve.png")
    plt.close(fig)
    print(f"  Saved → {FIG/'fig5_calibration_curve.png'}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 6: Latency Distribution
# ─────────────────────────────────────────────────────────────────────────────
if lat:
    print("Generating Figure 6: Latency bar…")
    keys = ["mean_ms", "p50_ms", "p95_ms", "p99_ms"]
    vals = [lat[k] for k in keys]
    labels = ["Mean", "P50", "P95", "P99"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, vals, color=COLORS[:4], edgecolor="white", width=0.5)
    ax.axhline(lat["sla_p99_ms"], color="red", linestyle="--",
               label=f"SLA={lat['sla_p99_ms']}ms")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.02,
                f"{v:.3f}ms", ha="center", fontsize=10)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("EdgePhish-5G Inference Latency Benchmark")
    ax.legend()
    fig.savefig(FIG / "fig6_latency_benchmark.png")
    plt.close(fig)
    print(f"  Saved → {FIG/'fig6_latency_benchmark.png'}")

print("\n" + "=" * 60)
print("  FIGURES & TABLES — GENERATION COMPLETE")
print("=" * 60)
print(f"  Figures : {FIG}")
print(f"  Tables  : {TBL}")
print("=" * 60)
