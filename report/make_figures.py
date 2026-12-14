"""Figures for the final report (report/figures/*.pdf) and the README (report/figures/*.png).

Run from the repository root:  .venv/bin/python report/make_figures.py
Data come from results/ (CSV) or, where noted, from the tables in docs/phaseN/summary.md.
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)

# Reference categorical palette (slots 1-4), fixed order, plus neutrals.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, GREY = "#0b0b0b", "#52514e", "#e4e3df", "#a5a4a0"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})

ONE_COL = 3.4   # inches, IEEE column width
TWO_COL = 7.0


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    # PNG copy for the README, on white so it reads in GitHub's dark mode too.
    fig.savefig(os.path.join(OUT, name.replace(".pdf", ".png")), bbox_inches="tight",
                dpi=220, facecolor="white", pad_inches=0.06)
    plt.close(fig)
    print("wrote", name)


def break_even(ax, label=True):
    ax.axhline(1.0, color=INK2, lw=0.9, ls="--", zorder=1)
    if label:
        ax.text(ax.get_xlim()[1], 1.0, " 1.0x", va="center", ha="left", color=INK2, fontsize=7)


def read_csv(path):
    with open(os.path.join(ROOT, path)) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- 1. schematic
def fig_schematic():
    """Sequential sampler vs one real Picard run (trained pi0, frame 0, W = 5, tol 1e-2).
    Windows from results/phase2/pi0_libero/runs.csv: 0-5 1-6 2-7 3-8 6-10 9-10."""
    windows = [(0, 5), (1, 6), (2, 7), (3, 8), (6, 10), (9, 10)]
    d = 10
    fig, ax = plt.subplots(figsize=(TWO_COL, 2.3))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    def box(x, y, w, color, text=None, tcolor="white"):
        ax.add_patch(plt.Rectangle((x + 0.04, y), w - 0.08, 0.62, color=color, lw=0))
        if text:
            ax.text(x + w / 2, y + 0.31, text, ha="center", va="center", color=tcolor, fontsize=6)

    # sequential row
    y0 = len(windows) + 1.5
    ax.text(-0.2, y0 + 0.31, "Sequential\n10 calls", ha="right", va="center", fontsize=7)
    for k in range(d):
        box(k, y0, 1, GREY, f"step {k + 1}")

    # Picard rounds
    for r, (s, e) in enumerate(windows):
        y = len(windows) - r - 0.2
        ax.text(-0.2, y + 0.31, f"Round {r + 1}", ha="right", va="center", fontsize=7)
        for k in range(d):
            if k < s:
                box(k, y, 1, "#cfe0f5")                # already accepted
            elif k < e:
                box(k, y, 1, ORANGE)                   # in this round's window
            else:
                box(k, y, 1, "#f1f0ec")                # not reached yet
        win = f"step {s + 1}" if e - s == 1 else f"steps {s + 1}-{e}"
        ax.text(d + 0.15, y + 0.31, f"{win}: one call, {e - s} stacked",
                ha="left", va="center", fontsize=6.5, color=INK2)
    ax.text(-0.2, len(windows) + 0.62, "Picard, W = 5", ha="right", va="center", fontsize=7,
            fontweight="bold")
    # legend
    ly = -1.15
    for lx, (color, lab) in zip([0, 6.4, 11.1], [(ORANGE, "evaluated in this round (one stacked call)"),
                       ("#cfe0f5", "accepted (two rounds agreed)"),
                       ("#f1f0ec", "not reached yet")]):
        ax.add_patch(plt.Rectangle((lx, ly), 0.35, 0.35, color=color, lw=0))
        ax.text(lx + 0.5, ly + 0.17, lab, va="center", fontsize=6.5)
    ax.set_xlim(-2.2, d + 4.4)
    ax.set_ylim(-1.4, y0 + 0.8)
    save(fig, "fig_schematic.pdf")


# ------------------------------------------------------------ 2. phase 1 ladder
def fig_ladder():
    """docs/phase1/summary.md, Key numbers (sequential, small model, one action chunk)."""
    rows = [
        ("fp32, plain launches", 11.2),
        ("fp32 + CUDA Graphs", 10.55),
        ("fp32 + fused q/k/v", 9.56),
        ("fp32 + attention v3b", 8.08),
        ("bf16 + CUDA Graphs", 7.50),
        ("bf16 + fused q/k/v", 6.76),
        ("bf16 + attention v3a", 5.69),
        ("bf16 + attention v3b", 5.29),
    ]
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.3))
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    colors = [BLUE if "bf16" in lab else GREY for lab in labels]
    ax.barh(labels, vals, color=colors, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.15, i, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
    ax.set_xlabel("time per action chunk (ms)")
    ax.set_xlim(0, 13)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_ladder.pdf")


# ------------------------------------------------------------------- 3. c(W)
def fig_cw():
    """Small model: docs/phase4/summary.md Result 1 (job 139662).
    pi0 size: results/phase5/{v3a,tc}/summary_tables.md."""
    Ws = [1, 2, 3, 4, 5, 8, 10, 12, 16]
    bf16 = [1.00, 1.13, 1.37, 1.49, 1.68, 2.45, 2.83, 3.14, 4.29]
    own = [1.00, 1.21, 1.60, 1.81, 2.02, 2.99, 3.52, 4.32, 5.53]
    fp32 = [1.00, 1.32, 1.76, 2.34, 2.59, 4.04, 4.85, 5.73, 7.94]
    W10 = list(range(1, 11))
    old = [1.00, 1.52, 2.10, 2.60, 3.08, 3.80, 4.29, 4.93, 5.34, 5.82]
    tc = [1.00, 1.14, 1.34, 1.55, 1.70, 1.98, 2.23, 2.99, 2.93, 3.07]

    fig, (a, b) = plt.subplots(1, 2, figsize=(TWO_COL, 2.3), sharey=True)
    for ax, xmax in ((a, 16), (b, 10)):
        xs = list(range(1, xmax + 1))
        ax.plot(xs, xs, color=GREY, ls=":", lw=1.0)
        ax.text(7.6, 8.2, "c(W) = W\n(no saving)", color=INK2, fontsize=6.5, ha="right")
        ax.set_xlabel("stacked steps W")
    a.plot(Ws, bf16, color=BLUE, marker="o")
    a.plot(Ws, own, color=ORANGE, marker="s")
    a.plot(Ws, fp32, color=AQUA, marker="^")
    for y, lab in ((bf16[-1], "bf16, cuBLAS\n(used)"), (own[-1], "bf16, our\ntensor-core GEMM"),
                   (fp32[-1], "fp32, cuBLAS")):
        a.text(16.5, y, lab, va="center", fontsize=6.5)
    a.set_xlim(0.5, 22.5)
    a.set_title("(a) Small model (width 512, 8 layers)")
    a.set_ylabel("c(W) = cost of one stacked call\n/ cost of one single call")
    a.set_ylim(0, 9)
    a.set_xticks([1, 2, 4, 5, 8, 10, 12, 16])
    b.plot(W10, old, color=YELLOW, marker="D")
    b.plot(W10, tc, color=BLUE, marker="o")
    b.text(10.3, old[-1], "old attention\nkernel (v3a)", va="center", fontsize=6.5)
    b.text(10.3, tc[-1], "tensor-core\nattention (tc)", va="center", fontsize=6.5)
    b.set_xlim(0.5, 13.3)
    b.set_title(r"(b) $\pi_0$ size (width 1024, 18 layers), real data")
    b.set_xticks(W10)
    fig.tight_layout()
    save(fig, "fig_cw.pdf")


# --------------------------------------------------------- 4. phase 2 rounds
def fig_rounds():
    rows = read_csv("results/phase2/pi0_libero/summary.csv")
    rows = [r for r in rows if r["init"] == "copy" and r["d"] == "10"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TWO_COL, 2.2))
    for W, color, mk, ls in ((2, BLUE, "o", "-"), (5, ORANGE, "s", "-"), (10, AQUA, "^", "--")):
        g = sorted((float(r["tol"]), float(r["R_median"]), float(r["speedup_pred_median"]))
                   for r in rows if int(r["W"]) == W)
        tols = [x[0] for x in g]
        a.plot(tols, [x[1] for x in g], color=color, marker=mk, ls=ls, label=f"W = {W}")
        b.plot(tols, [x[2] for x in g], color=color, marker=mk, ls=ls, label=f"W = {W}")
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xlabel("tolerance (looser to the right)")
    a.axhline(10, color=GREY, ls=":", lw=1.0)
    a.text(1.5e-2, 10.15, "sequential: 10 calls", color=INK2, fontsize=6.5, va="bottom")
    a.set_ylim(0, 11)
    a.set_ylabel("median rounds R")
    a.set_title(r"(a) Rounds needed, trained $\pi_0$, 16 frames")
    a.legend(loc="lower left")
    b.set_ylim(0.5, 1.5)
    b.set_ylabel("predicted speedup")
    b.set_title("(b) Predicted speedup d / (R c(W))")
    break_even(b)
    b.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_rounds.pdf")


# ------------------------------------------------------------ 5. warm start
def fig_warmstart():
    """docs/phase2/summary.md Results 3 and 4 (trained pi0, d = 10)."""
    gaps = ["1\n(0.3%)", "5\n(1%)", "10\n(8%)", "25\n(9%)", "50\n(30%)"]
    x = list(range(len(gaps)))
    cold = [1.11, 1.11, 1.11, 1.11, 1.11]
    warm = [3.61, 1.79, 1.12, 1.12, 1.11]
    safe_x, safe = [0, 1], [1.25, 1.08]
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.3))
    ax.plot(x, warm, color=ORANGE, marker="o", label="warm start (median)")
    ax.plot(x, cold, color=BLUE, marker="s", label="from noise (median)")
    ax.plot(safe_x, safe, color=AQUA, marker="^", ls="none", markersize=6,
            label="warm start, all frames $\\leq$1% error")
    ax.text(2, 0.78, "no setting met\nthe 1% limit", color=AQUA, fontsize=6.5, ha="center",
            va="center")
    for xi, v in zip(x[:2], warm[:2]):
        ax.text(xi + 0.12, v, f"{v:.2f}x", va="center", fontsize=6.5)
    ax.set_xticks(x, gaps)
    ax.set_xlabel("frames between calls (how much the actions change)")
    ax.set_ylabel("speedup (predicted)")
    ax.set_ylim(0.6, 4.0)
    ax.set_xlim(-0.3, 4.5)
    break_even(ax, label=False)
    ax.legend(loc="upper right")
    save(fig, "fig_warmstart.pdf")


# ---------------------------------------------------------------- 6. phase 5
def fig_phase5():
    """results/phase5/tc/summary_tables.md and results/phase5/v3a/summary_tables.md (medians, 4 frames)."""
    Ws = [1, 2, 3, 4, 5, 8, 10]
    t1 = [1.01, 1.15, 1.24, 1.21, 1.17, 0.86, 0.85]
    t3 = [1.01, 1.09, 1.01, 1.05, 1.06, 0.77, 0.76]
    t2 = [1.01, 1.02, 0.95, 0.97, 0.95, 0.67, 0.67]
    old = [1.00, 0.89, 0.85, 0.77, 0.71, 0.54, 0.50]
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.3))
    ax.plot(Ws, t1, color=BLUE, marker="o", label="tc, tol $10^{-1}$")
    ax.plot(Ws, t3, color=ORANGE, marker="s", label="tc, tol $3\\times10^{-2}$")
    ax.plot(Ws, t2, color=AQUA, marker="^", label="tc, tol $10^{-2}$")
    ax.plot(Ws, old, color=YELLOW, marker="D", label="old attention, tol $10^{-1}$")
    ax.set_xlabel("window size W")
    ax.set_ylabel("measured speedup over sequential\n(same kernels on both sides)")
    ax.set_xticks(Ws)
    ax.set_ylim(0.4, 1.6)
    ax.set_xlim(0.6, 10.6)
    break_even(ax, label=False)
    ax.annotate("1.24x", (3, 1.24), xytext=(1.5, 1.4), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.legend(loc="upper right", ncol=1)
    save(fig, "fig_phase5.pdf")


# ---------------------------------------------------------------- 7. Amdahl
def fig_amdahl():
    """results/phase5/tc/summary_tables.md section 3 (bf16 PaliGemma prefix 167.4 ms)."""
    prefix = 167.4
    rows = [("old kernel, sequential", 93.3), ("tc, sequential", 30.0), ("tc, best Picard", 24.2)]
    fig, ax = plt.subplots(figsize=(ONE_COL, 1.45))
    labels = [r[0] for r in rows][::-1]
    exp = [r[1] for r in rows][::-1]
    ax.barh(labels, [prefix] * 3, color=GREY, height=0.6, label="vision-language prefix (PyTorch)")
    ax.barh(labels, exp, left=[prefix] * 3, color=BLUE, height=0.6,
            label="action expert, 10 steps (our CUDA)")
    for i, e in enumerate(exp):
        ax.text(prefix + e + 3, i, f"{prefix + e:.0f} ms", va="center", fontsize=6.5)
    ax.set_xlim(0, 300)
    ax.set_xlabel("time per action chunk, bf16 (ms)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=1)
    save(fig, "fig_amdahl.pdf")


# ---------------------------------------------------------------- 8. OpenMP
def fig_openmp():
    """docs/phase4/summary.md Result 5 (n = 1600) and Result 7 (n = 2^20, scaling)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(TWO_COL, 2.2))
    names = ["scan\n1", "scan\n5", "scan\n10", "scan\n16", "max\n5", "max\n16", "std"]
    cpu = [0.53, 1.02, 1.68, 2.43, 0.94, 1.34, 1.02]
    gpu = [1.98, 1.96, 2.08, 1.96, 2.67, 2.67, 2.37]
    x = list(range(len(names)))
    w = 0.38
    a.bar([i - w / 2 for i in x], cpu, width=w, color=BLUE, label="CPU, best thread count")
    a.bar([i + w / 2 for i in x], gpu, width=w, color=ORANGE, label="GPU kernel")
    a.set_xticks(x, names)
    a.set_ylabel("time (µs)")
    a.set_xlabel("kernel and W (max = max change)")
    a.set_title("(a) Our size, n = 1600 values per step")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper left")
    a.set_ylim(0, 3.6)
    cores = [1, 8, 48]
    b.plot(cores, [1, 7.4, 14.3], color=BLUE, marker="o", label="scan W = 4 (fits in cache)")
    b.plot(cores, [1, 4.8, 16.1], color=ORANGE, marker="s", label="scan W = 16 (fits in CPU L3)")
    b.plot(cores, [1, 3.7, 10.4], color=AQUA, marker="^", label="scan W = 32 (from DRAM)")
    b.plot(cores, [1, 2.1, 4.7], color=YELLOW, marker="D", label="max change W = 32 (DRAM)")
    b.set_xscale("log", base=2)
    b.set_xticks(cores, [str(c) for c in cores])
    b.set_xlabel("CPU cores (one thread per core)")
    b.set_ylabel("speedup over 1 core")
    b.set_title("(b) OpenMP scaling, n = $2^{20}$")
    b.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_openmp.pdf")


if __name__ == "__main__":
    fig_schematic()
    fig_ladder()
    fig_cw()
    fig_rounds()
    fig_warmstart()
    fig_phase5()
    fig_amdahl()
    fig_openmp()
