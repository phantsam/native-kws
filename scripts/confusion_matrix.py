"""Confusion matrix for an on-chip eval run (eval_onchip.py output).

Usage:
  python scripts/confusion_matrix.py --run deploy/esp32_kws/onchip_eval_bcresnet-2_esp32s3.json \
      --features deploy/onchip/eval_features.npz --png out.png --csv out.csv
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--features", required=True)
ap.add_argument("--png")
ap.add_argument("--csv")
ap.add_argument("--title", default="ESP32-S3, BC-ResNet-2 int8")
a = ap.parse_args()

r = json.load(open(a.run))
z = np.load(a.features)
labels = [str(s) for s in z["labels"]]
y = z["label"]
n = len(labels)
idx = sorted(int(k) for k in r["per_clip"])
cm = np.zeros((n, n), int)
for i in idx:
    cm[y[i], r["per_clip"][str(i)]["pred"]] += 1

acc = np.trace(cm) / cm.sum() * 100
print(f"clips {cm.sum()}  accuracy {acc:.2f}%\n")
short = [l.strip("_")[:7] for l in labels]
print("true \\ pred " + "".join(f"{s:>8}" for s in short) + "   recall")
for t in range(n):
    rec = cm[t, t] / cm[t].sum() * 100
    print(f"{short[t]:>11} " + "".join(f"{v:>8}" for v in cm[t]) + f"   {rec:5.1f}%")
prec = np.diag(cm) / np.maximum(cm.sum(0), 1) * 100
print(f"{'precision':>11} " + "".join(f"{p:>7.1f}%" for p in prec))

print("\nlargest confusions:")
off = [(cm[t, p], labels[t], labels[p]) for t in range(n) for p in range(n) if t != p and cm[t, p]]
for c, t, p in sorted(off, reverse=True)[:10]:
    print(f"  {t:>10} -> {p:<10} {c}")

if a.csv:
    with open(a.csv, "w") as f:
        f.write("true/pred," + ",".join(labels) + ",recall\n")
        for t in range(n):
            f.write(labels[t] + "," + ",".join(map(str, cm[t])) + f",{cm[t, t] / cm[t].sum():.4f}\n")
        f.write("precision," + ",".join(f"{p / 100:.4f}" for p in prec) + ",\n")

if a.png:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for t in range(n):
        for p in range(n):
            if cm[t, p]:
                ax.text(p, t, cm[t, p], ha="center", va="center", fontsize=9,
                        color="white" if norm[t, p] > 0.5 else "black")
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), [f"{l} ({cm[t, t] / cm[t].sum() * 100:.1f}%)" for t, l in enumerate(labels)])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (recall)")
    ax.set_title(f"{a.title}: {acc:.2f}% on {cm.sum()} clips")
    fig.tight_layout()
    fig.savefig(a.png, dpi=130)
    print("\nsaved", a.png)
