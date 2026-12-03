"""
Usage:  python3 plot_q2_5.py results_Q2_5.csv
"""
import csv
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

csv_file = sys.argv[1] if len(sys.argv) > 1 else "results_Q2_5.csv"

# 1. Read CSV
times = defaultdict(dict)   # times[implementation][size] = ms
sizes = []

with open(csv_file) as f:
    for row in csv.reader(f):
        if not row or row[0] != "CSV":
            continue
        kind = row[1]
        size = int(row[2])          # square matrices: m = n = p
        if size not in sizes:
            sizes.append(size)

        if kind == "CPU implementation":
            times["CPU"][size] = float(row[5])
        elif kind == "matmul naive":
            times["gemm (naive)"][size] = float(row[5])
        elif kind == "matmul tiled":
            name = f"tiled {row[5]}x{row[6]}"
            times[name][size] = float(row[7])

sizes.sort()
implementations = ["CPU", "gemm (naive)", "tiled 8x8", "tiled 16x16", "tiled 32x32"]
colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def style_axes(ax):
    """Recessive grid and axes, so the bars stand out."""
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")


x = np.arange(len(sizes))

# 2. All implementations in one chart, log y-axis
fig, ax = plt.subplots(figsize=(12, 5.5))
n_impl = len(implementations)
width = 0.8 / n_impl

for i, (impl, color) in enumerate(zip(implementations, colors)):
    values = [times[impl][s] for s in sizes]
    offset = (i - (n_impl - 1) / 2) * width
    ax.bar(x + offset, values, width, label=impl, color=color,
           edgecolor="white", linewidth=1)

ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels([f"{s}" for s in sizes])
ax.set_xlabel("Matrix size N  (A: N x N, B: N x N)")
ax.set_ylabel("Runtime [ms], log scale")
ax.set_title("Runtime of CPU, matmul and tiled_gemm")
ax.legend(ncol=n_impl, loc="upper left", frameon=False)
style_axes(ax)
fig.tight_layout()
fig.savefig("q2_5_all_log.png", dpi=200)
plt.close(fig)

# 3. GPU kernels only: speedup relative to naive gemm (> 1 = faster than naive)
gpu_tiled = ["tiled 8x8", "tiled 16x16", "tiled 32x32"]
fig, ax = plt.subplots(figsize=(12, 5))
width = 0.8 / len(gpu_tiled)

for i, impl in enumerate(gpu_tiled):
    speedup = [times["gemm (naive)"][s] / times[impl][s] for s in sizes]
    offset = (i - (len(gpu_tiled) - 1) / 2) * width
    ax.bar(x + offset, speedup, width, label=impl,
           color=colors[implementations.index(impl)],
           edgecolor="white", linewidth=1)

ax.axhline(1.0, color="#555555", linewidth=1.2, linestyle="--",
           label="naive gemm (= 1.0)")
ax.set_xticks(x)
ax.set_xticklabels([f"{s}" for s in sizes])
ax.set_xlabel("Matrix size N  (A: N x N, B: N x N)")
ax.set_ylabel("Speedup vs. naive gemm")
ax.set_title("tiled_gemm relative to naive gemm")
ax.legend(ncol=len(gpu_tiled) + 1, loc="upper left", frameon=False)
style_axes(ax)
fig.tight_layout()
fig.savefig("q2_5_speedup.png", dpi=200)
plt.close(fig)


print("Saved: q2_5_all_log.png, q2_5_speedup.png")
