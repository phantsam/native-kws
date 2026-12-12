"""Accuracy and latency graphs for the on-chip eval runs (board 1 ESP32 vs ESP32-S3).

Usage:
  python scripts/plot_onchip.py --out-dir <folder>
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--features", default="deploy/onchip/eval_features.npz")
ap.add_argument("--esp32", default="deploy/esp32_kws/onchip_eval_bcresnet-2.json")
ap.add_argument("--s3", default="deploy/esp32_kws/onchip_eval_bcresnet-2_esp32s3.json")
ap.add_argument("--out-dir", required=True)
a = ap.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)

z = np.load(a.features)
labels = [str(s) for s in z["labels"]]
y = z["label"]
fp = z["host_float_pred"]
runs = {"ESP32 (board 1)": json.load(open(a.esp32)), "ESP32-S3": json.load(open(a.s3))}


def preds(r):
    idx = np.array(sorted(int(k) for k in r["per_clip"]))
    return idx, np.array([r["per_clip"][str(i)]["pred"] for i in idx]), \
        np.array([r["per_clip"][str(i)]["us"] for i in idx]) / 1000


C_FLOAT, C_E32, C_S3 = "#888780", "#D85A30", "#1D9E75"

# ---- accuracy ----
idx, p_s3, _ = preds(runs["ESP32-S3"])
_, p_e32, _ = preds(runs["ESP32 (board 1)"])
acc_float = (fp[idx] == y[idx]).mean() * 100
acc_e32 = (p_e32 == y[idx]).mean() * 100
acc_s3 = (p_s3 == y[idx]).mean() * 100

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 2.6]})
names = ["Float model\n(PC)", "int8\nESP32 (board 1)", "int8\nESP32-S3"]
vals = [acc_float, acc_e32, acc_s3]
bars = ax1.bar(names, vals, color=[C_FLOAT, C_E32, C_S3], width=0.6)
for b, v in zip(bars, vals):
    ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", fontsize=11, fontweight="bold")
ax1.set_ylim(95, 99)
ax1.set_ylabel("Accuracy (%)")
ax1.set_title(f"Overall accuracy, {len(idx)} test clips")
ax1.grid(axis="y", alpha=0.3)

x = np.arange(len(labels))
rec_f = [(fp[idx][y[idx] == c] == c).mean() * 100 for c in range(len(labels))]
rec_s3 = [(p_s3[y[idx] == c] == c).mean() * 100 for c in range(len(labels))]
w = 0.38
ax2.bar(x - w / 2, rec_f, w, color=C_FLOAT, label="Float model (PC)")
ax2.bar(x + w / 2, rec_s3, w, color=C_S3, label="int8 on ESP32-S3 (same as board 1)")
for i, v in enumerate(rec_s3):
    ax2.text(i + w / 2, v + 0.2, f"{v:.1f}", ha="center", fontsize=8)
ax2.set_xticks(x, labels, rotation=30, ha="right")
ax2.set_ylim(85, 101)
ax2.set_ylabel("Recall (%)")
ax2.set_title("Accuracy per word")
ax2.legend(loc="lower right")
ax2.grid(axis="y", alpha=0.3)
fig.suptitle("BC-ResNet-2 keyword spotting: accuracy", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(out / "accuracy_graph.png", dpi=130)
print("saved", out / "accuracy_graph.png")
print(f"float {acc_float:.2f}  esp32 {acc_e32:.2f}  s3 {acc_s3:.2f}")

# ---- latency ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.6]})
stats = {}
for (name, r), c in zip(runs.items(), [C_E32, C_S3]):
    _, _, ms = preds(r)
    stats[name] = ms
    print(f"{name}: mean {ms.mean():.1f} ms  min {ms.min():.1f}  max {ms.max():.1f}  sd {ms.std():.2f}")
means = [stats[n].mean() for n in runs]
bars = ax1.bar(list(runs), means, color=[C_E32, C_S3], width=0.55)
for b, v in zip(bars, means):
    ax1.text(b.get_x() + b.get_width() / 2, v + 15, f"{v:.1f} ms", ha="center", fontsize=11, fontweight="bold")
ax1.axhline(1000, color="#444", ls="--", lw=1)
ax1.text(1.3, 1010, "1 s audio window", ha="right", va="bottom", fontsize=9, color="#444")
ax1.set_ylim(0, 1150)
ax1.set_ylabel("Time per inference (ms)")
ax1.set_title(f"Mean latency: S3 is {means[0] / means[1]:.1f}x faster")
ax1.grid(axis="y", alpha=0.3)

clip = np.arange(len(stats["ESP32-S3"]))
for (name, ms), c in zip(stats.items(), [C_E32, C_S3]):
    ax2.plot(clip, ms, ".", ms=1.5, color=c, label=f"{name}: {ms.min():.1f}-{ms.max():.1f} ms")
ax2.set_ylim(0, 1100)
ax2.set_xlabel("Test clip number")
ax2.set_ylabel("Time per inference (ms)")
ax2.set_title("Latency of every clip (flat = steady, no slow-downs)")
ax2.legend(loc="center right", markerscale=8)
ax2.grid(alpha=0.3)
fig.suptitle("BC-ResNet-2 int8: on-chip inference time", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(out / "latency_graph.png", dpi=130)
print("saved", out / "latency_graph.png")
