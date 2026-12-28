"""Draw examples/eurosat/speed.png from the committed result files."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FOLDER = Path(__file__).parents[1] / "examples/eurosat"
ROWS = [("CPU, full precision", "cpu", "fp32"), ("CPU, INT8", "cpu", "int8"),
        ("CUDA, full precision", "cuda", "fp32"), ("TensorRT, full precision", "tensorrt", "fp32"),
        ("TensorRT, FP16", "tensorrt-fp16", "fp32"), ("TensorRT, INT8", "tensorrt", "int8-trt")]


def value(run, network, kind, batch, key):
    report = json.loads((FOLDER / f"results/rtx2060-{run}-batch{batch}.json").read_text())
    return report["models"][f"eurosat-{network}-{kind}"][key]


fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, layout="constrained")
y = np.arange(len(ROWS))
for ax, batch, key, scale, form, title in (
        (axes[0], 1, "latency_ms_median", 1, "{:.2f}", "One image at a time: ms per image (lower is better)"),
        (axes[1], 64, "images_per_second", 1000, "{:.1f}", "64 at a time: thousand images per second (higher is better)")):
    for offset, network, color in ((-.2, "plain", "#0b5fa5"), (.2, "separable", "#c8641b")):
        values = [value(run, network, kind, batch, key)/scale for _, run, kind in ROWS]
        bars = ax.barh(y+offset, values, height=.38, color=color, label=f"{network.capitalize()} network")
        ax.bar_label(bars, [form.format(v) for v in values], padding=3, fontsize=9)
    ax.set_title(title, fontsize=10.5)
    ax.margins(x=.12)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(y, [r[0] for r in ROWS])
axes[0].invert_yaxis()
axes[0].legend(loc="lower right", frameon=False)
fig.supxlabel("Laptop with Core i7-10750H (one thread) and GeForce RTX 2060. Accuracy of every bar: 96.2 to 96.7%", fontsize=9)
fig.savefig(FOLDER / "speed.png", dpi=130)
