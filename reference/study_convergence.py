"""Phase 2 convergence study: how many Picard rounds R, and what speedup, for which settings.

Sweeps tolerance x window W x steps d x initial guess over several (weight seed, input seed)
pairs, compares every result with the sequential sampler, and combines R with the Phase 1
call-cost table c(W) into a predicted speedup  d / sum_rounds c(window size).

Usage (CPU is enough for the small preset; ~10-20 min for the default sweep on a laptop):
    python reference/study_convergence.py --preset small --out results/phase2/small
    python reference/study_convergence.py --preset tiny --quick      # smoke test, seconds

Writes  runs.csv (one row per run), summary.csv (median/max over seeds),
        r_vs_tol.png, speedup_vs_tol.png, error_vs_tol.png, and prints a short table.
"""

import argparse
import csv
import dataclasses
import math
import os
import statistics
import sys
import time
from collections import defaultdict

import torch

from model import PRESETS, init_params, make_context
from picard import picard, rel_err
from sampler import sample_euler

# Phase 1 call cost c(W) = time(one call with W stacked steps) / time(one step):
# bf16 + CUDA Graphs + fused q/k/v + attention v3b, small preset, RTX 4000 Ada (euler01),
# test_attn_model. Source: docs/phase1/summary.md, "Stacking cost" table.
# Missing W are linearly interpolated; W > 16 is not measured (speedup left empty).
C_PHASE1_BF16 = {1: 1.00, 2: 1.13, 3: 1.38, 4: 1.50, 5: 1.70, 8: 2.42, 10: 2.77, 16: 4.17}


def call_cost(w, table=C_PHASE1_BF16):
    if w in table:
        return table[w]
    ks = sorted(table)
    if w < ks[0] or w > ks[-1]:
        return math.nan
    lo = max(k for k in ks if k < w)
    hi = min(k for k in ks if k > w)
    return table[lo] + (table[hi] - table[lo]) * (w - lo) / (hi - lo)


def predicted_speedup(d, windows):
    """d sequential calls of cost 1 vs one call of cost c(e - s) per Picard round.
    Ignores scan/reduction/sync overhead (measured in Phase 4), so it is an upper bound."""
    return d / sum(call_cost(e - s) for s, e in windows)


def parse_seeds(text):
    return [tuple(int(v) for v in pair.split(":")) for pair in text.split(",")]


def run_sweep(args):
    torch.set_grad_enabled(False)
    base = PRESETS[args.preset]
    rows = []
    t0 = time.time()
    for d in args.d:
        cfg = dataclasses.replace(base, num_steps=d)
        for wseed, iseed in args.seeds:
            p = init_params(cfg, wseed)
            ctx = make_context(cfg, iseed)
            xs_seq, _ = sample_euler(p, ctx, cfg)
            for W in [w for w in args.W if w <= d]:
                for init in args.init:
                    for tol in args.tol:
                        r = picard(p, ctx, cfg, W, tol, init=init)
                        rows.append({
                            "preset": args.preset, "d": d, "W": W, "tol": tol, "init": init,
                            "wseed": wseed, "iseed": iseed,
                            "R": r.rounds, "nfe": r.nfe,
                            "action_err": rel_err(r.xs[-1], xs_seq[-1]),
                            "traj_err": rel_err(r.xs, xs_seq),
                            "speedup_pred": predicted_speedup(d, r.windows),
                            "windows": " ".join(f"{s}-{e}" for s, e in r.windows),
                        })
            print(f"  d={d} seeds={wseed}:{iseed} done ({time.time() - t0:.0f}s)", file=sys.stderr)
    return rows


def summarise(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["d"], r["W"], r["init"], r["tol"])].append(r)
    out = []
    for (d, W, init, tol), g in sorted(groups.items()):
        Rs = [r["R"] for r in g]
        sp = [r["speedup_pred"] for r in g]
        out.append({
            "d": d, "W": W, "init": init, "tol": tol, "n": len(g),
            "R_median": statistics.median(Rs), "R_min": min(Rs), "R_max": max(Rs),
            "nfe_median": statistics.median(r["nfe"] for r in g),
            "action_err_median": statistics.median(r["action_err"] for r in g),
            "action_err_max": max(r["action_err"] for r in g),
            "speedup_pred_median": statistics.median(sp),
            "speedup_pred_min": min(sp),
        })
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- plots
# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2)


def plot(summary, out_dir, d, init, plot_W):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = [s for s in summary if s["d"] == d and s["init"] == init]
    Ws = [w for w in plot_W if any(s["W"] == w for s in sel)][:3]
    if not Ws:
        return []

    def series(W, key):
        pts = sorted((s["tol"], s) for s in sel if s["W"] == W)
        return [t for t, _ in pts], [s for _, s in pts]

    figs = []
    specs = [
        ("r_vs_tol.png", f"Picard rounds R to converge (d = {d}, init = {init})",
         "R (batched calls)", "R_median", ("R_min", "R_max"), d, f"sequential = {d} calls"),
        ("speedup_vs_tol.png", f"Predicted speedup with Phase 1 bf16 call cost (d = {d})",
         "d / sum c(W)  (upper bound)", "speedup_pred_median", None, 1.0, "break-even"),
        ("error_vs_tol.png", f"Final action error vs sequential (d = {d})",
         "max |picard - seq| / max |seq|", "action_err_median", None, None, None),
    ]
    for fname, title, ylabel, key, band, ref, ref_label in specs:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
        fig.patch.set_facecolor("#fcfcfb")
        ax.set_facecolor("#fcfcfb")
        for i, W in enumerate(Ws):
            tols, ss = series(W, key)
            ys = [s[key] for s in ss]
            ax.plot(tols, ys, color=SERIES[i], linewidth=2, marker="o", markersize=5, label=f"W = {W}")
            if band:
                ax.fill_between(tols, [s[band[0]] for s in ss], [s[band[1]] for s in ss],
                                color=SERIES[i], alpha=0.12, linewidth=0)
        if ref is not None:
            ax.axhline(ref, color=INK2, linewidth=1, linestyle="--")
            ax.annotate(ref_label, (1, ref), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                        textcoords="offset points", ha="right", fontsize=8, color=INK2)
        ax.set_xscale("log")
        ax.invert_xaxis()   # looser -> tighter, left to right
        if key == "action_err_median":
            ax.set_yscale("log")
        _style(ax, title, "tolerance (looser -> tighter)", ylabel)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
        fig.tight_layout()
        path = os.path.join(out_dir, fname)
        fig.savefig(path, facecolor=fig.get_facecolor())
        plt.close(fig)
        figs.append(path)
    return figs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="small", choices=sorted(PRESETS))
    ap.add_argument("--out", default=None, help="output dir (default results/phase2/<preset>)")
    ap.add_argument("--d", type=int, nargs="+", default=[10, 16, 20])
    ap.add_argument("--W", type=int, nargs="+", default=[1, 2, 3, 4, 5, 8, 10, 16, 20])
    ap.add_argument("--tol", type=float, nargs="+", default=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5])
    ap.add_argument("--init", nargs="+", default=["copy", "extrapolate"], choices=["copy", "extrapolate"])
    ap.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0:1,1:2,2:3"),
                    help="comma-separated weight_seed:input_seed pairs")
    ap.add_argument("--plot-W", type=int, nargs="+", default=[2, 5, 10])
    ap.add_argument("--quick", action="store_true", help="tiny sweep for a smoke test")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--replot", action="store_true", help="only redraw the plots from <out>/summary.csv")
    args = ap.parse_args()
    if args.replot:
        out = args.out or os.path.join("results", "phase2", args.preset)
        with open(os.path.join(out, "summary.csv")) as f:
            summary = [{k: (v if k == "init" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
        for s in summary:
            s["d"], s["W"] = int(s["d"]), int(s["W"])
        figs = plot(summary, out, d=10 if 10 in args.d else args.d[0], init=args.init[0], plot_W=args.plot_W)
        print("redrew", ", ".join(figs))
        return
    if args.quick:
        args.d, args.W, args.tol, args.seeds = [10], [1, 5, 10], [1e-1, 1e-2, 1e-3], [(0, 1)]
    if args.threads:
        torch.set_num_threads(args.threads)
    out = args.out or os.path.join("results", "phase2", args.preset)
    os.makedirs(out, exist_ok=True)

    rows = run_sweep(args)
    write_csv(os.path.join(out, "runs.csv"), rows)
    summary = summarise(rows)
    write_csv(os.path.join(out, "summary.csv"), summary)
    figs = plot(summary, out, d=10 if 10 in args.d else args.d[0], init=args.init[0], plot_W=args.plot_W)

    print(f"\n{len(rows)} runs -> {out}/  ({', '.join(os.path.basename(f) for f in figs)})")
    print(f"{'d':>3} {'W':>3} {'init':>11} {'tol':>7} | {'R med':>5} {'[min,max]':>9} | "
          f"{'act err':>8} | {'speedup':>7}")
    for s in summary:
        if s["tol"] in (1e-1, 1e-2, 1e-3) and s["W"] in (1, 2, 5, 10, s["d"]):
            rng = f"[{s['R_min']},{s['R_max']}]"
            print(f"{s['d']:>3} {s['W']:>3} {s['init']:>11} {s['tol']:>7.0e} | {s['R_median']:>5g} {rng:>9} | "
                  f"{s['action_err_median']:>8.1e} | {s['speedup_pred_median']:>6.2f}x")


if __name__ == "__main__":
    main()
