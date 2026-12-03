"""Phase 5: turn the overnight outputs into the tables for the write-up (docs/phase5/summary.md).

    python reference/summarize_phase5.py [--results results/phase5] [--prefix-log pdvla-p5-prefix-*.out]
                                         [--bench-log pdvla-p5-bench-*.out] [--png]

Reads   results/phase5/bench_frame_XX_<prec>_<job>.csv  (one per frame, from scripts/run_phase5_bench.sh; the
        newest per frame and precision is used), the bench log (c(w) table of the first run) and the prefix
        timing log (reference/time_prefix.py). Writes results/phase5/summary_tables.md and prints it.
Tables  1  Picard vs sequential per (tol, W): median [min, max] over frames of R, speedup (graph mode vs the
           sequential graph), action error on the real dims vs PyTorch fp32 and vs our sequential chunk
        2  c(w) at pi0 size and the formula d / (R c(W)) vs the measured speedup
        3  whole model: PaliGemma prefix + denoising loop, with and without Picard (Amdahl)
Frames are NOT independent samples (consecutive LIBERO frames of a few episodes): say how many there are.
"""

import argparse
import csv
import glob
import os
import re
import statistics as st
from collections import defaultdict


def newest_per_frame(results, prec):
    best = {}
    for path in glob.glob(os.path.join(results, f"bench_frame_*_{prec}_*.csv")):
        m = re.match(r"bench_(frame_\d+)_" + prec + r"_(\d+)\.csv", os.path.basename(path))
        if m and (m.group(1) not in best or int(m.group(2)) > best[m.group(1)][0]):
            best[m.group(1)] = (int(m.group(2)), path)
    return {k: v[1] for k, v in sorted(best.items())}


def rng(xs, fmt="{:.2f}"):
    return f"{fmt.format(st.median(xs))} [{fmt.format(min(xs))}, {fmt.format(max(xs))}]"


def table_picard(files):
    rows = defaultdict(list)
    seq_ms, floor, gpu = [], [], ""
    for fr, path in files.items():
        for r in csv.DictReader(open(path)):
            rows[(float(r["tol"]), int(r["W"]))].append(r)
            gpu = r["gpu"]
        seq_ms.append(float(r["seq_graph_ms"]))
        floor.append(float(r.get("seq_floor_real_vs_ref", "nan")))
    out = [f"GPU: {gpu}; {len(files)} frames; sequential graph baseline {rng(seq_ms, '{:.3f}')} ms per chunk; "
           f"sequential vs PyTorch fp32 on the real dims (precision floor) {rng(floor, '{:.1e}')}", "",
           "| tol | W | R | nfe | speedup vs seq graph | graph ms | real-dims err vs fp32 | real-dims err vs seq | not converged |",
           "|---|---|---|---|---|---|---|---|---|"]
    for (tol, W) in sorted(rows):
        rs = rows[(tol, W)]
        f = lambda k: [float(r[k]) for r in rs]
        nc = sum(1 for r in rs if r["converged"] == "0")
        out.append(f"| {tol:g} | {W} | {rng(f('R'), '{:.0f}')} | {rng(f('nfe'), '{:.0f}')} | "
                   f"{rng(f('graph_speedup_vs_graph'))}x | {rng(f('picard_graph_ms'), '{:.2f}')} | "
                   f"{rng(f('err_real_vs_ref'), '{:.1e}')} | {rng(f('err_real_vs_seq'), '{:.1e}')} | {nc}/{len(rs)} |")
    return out, rows, seq_ms


def parse_cw(log):
    """c(w) from the first '[1] one network call' table of the bench log."""
    if not log:
        return {}
    cw, on = {}, False
    for ln in open(log):
        if ln.startswith("[1] one network call"):
            on = True
        elif on and ln.startswith("[2]"):
            break
        elif on:
            m = re.match(r"\s+(\d+)\s+([\d.]+)\s+\d+%\s+([\d.]+)", ln)
            if m:
                cw[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return cw


def table_cw(cw, rows):
    out = ["| w | call us | c(w) |", "|---|---|---|"]
    out += [f"| {w} | {us:.0f} | {c:.2f} |" for w, (us, c) in sorted(cw.items())]
    out += ["", "Predicted d / (R c(W)) vs measured speedup (graph mode), median over frames:", "",
            "| tol | W | formula | measured | measured / formula |", "|---|---|---|---|---|"]
    for (tol, W) in sorted(rows):
        rs = rows[(tol, W)]
        fo = st.median(float(r["formula_speedup"]) for r in rs)
        me = st.median(float(r["graph_speedup_vs_graph"]) for r in rs)
        out.append(f"| {tol:g} | {W} | {fo:.2f}x | {me:.2f}x | {me / fo:.2f} |")
    return out


def parse_prefix(log):
    res = defaultdict(list)
    gpu = ""
    for ln in open(log):
        if ln.startswith("GPU:"):
            gpu = ln.strip()
        m = re.match(r"(fp32|bf16),(\d+),([\d.]+),([\d.]+),([\d.]+),([\d.]+)", ln)
        if m:
            res[m.group(1)].append((float(m.group(3)), float(m.group(4)), float(m.group(6))))
    return gpu, res


def table_amdahl(prefix_log, rows, seq_ms):
    gpu, res = parse_prefix(prefix_log)
    seq = st.median(seq_ms)
    best = max(rows, key=lambda k: st.median(float(r["graph_speedup_vs_graph"]) for r in rows[k]))
    pic = st.median(float(r["picard_graph_ms"]) for r in rows[best])
    out = [f"{gpu} (PyTorch/LeRobot timing; our expert: sequential {seq:.2f} ms, best Picard case tol {best[0]:g} "
           f"W {best[1]} {pic:.2f} ms, bf16 CUDA).", "",
           "| prefix precision | prefix ms | LeRobot expert share | whole chunk, sequential ms | whole chunk, Picard ms | whole-model speedup |",
           "|---|---|---|---|---|---|"]
    for mode, v in res.items():
        pre = st.median(x[0] for x in v)
        share = st.median(x[2] for x in v)
        out.append(f"| {mode} | {pre:.1f} | {share:.0%} | {pre + seq:.1f} | {pre + pic:.1f} | {(pre + seq) / (pre + pic):.2f}x |")
    return out


def newest(pattern):
    fs = sorted(glob.glob(pattern), key=lambda p: int(re.findall(r"(\d+)\.out$", p)[0]) if re.findall(r"(\d+)\.out$", p) else 0)
    return fs[-1] if fs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/phase5")
    ap.add_argument("--prefix-log", default=None)
    ap.add_argument("--bench-log", default=None)
    ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    prefix_log = a.prefix_log or newest("pdvla-p5-prefix-*.out")
    bench_log = a.bench_log or newest("pdvla-p5-bench-*.out")
    out = []
    for prec in ("bf16", "fp32"):
        files = newest_per_frame(a.results, prec)
        if not files:
            continue
        t, rows, seq_ms = table_picard(files)
        out += [f"## 1. Picard vs sequential, {prec} ({len(files)} frames)", ""] + t + [""]
        if prec == "bf16":
            cw = parse_cw(bench_log)
            if cw:
                out += ["## 2. c(w) at pi0 size, bf16", ""] + table_cw(cw, rows) + [""]
            if prefix_log and os.path.exists(prefix_log):
                out += ["## 3. Whole model (Amdahl)", ""] + table_amdahl(prefix_log, rows, seq_ms) + [""]
            if a.png:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(6, 4))
                for tol in sorted({k[0] for k in rows}):
                    ws = sorted(w for (t_, w) in rows if t_ == tol)
                    ax.plot(ws, [st.median(float(r["graph_speedup_vs_graph"]) for r in rows[(tol, w)]) for w in ws],
                            marker="o", label=f"tol {tol:g}")
                ax.axhline(1.0, color="gray", lw=0.8)
                ax.set_xlabel("window W"); ax.set_ylabel("speedup vs sequential graph"); ax.legend()
                fig.tight_layout(); fig.savefig(os.path.join(a.results, "speedup_vs_W.png"), dpi=150)
    text = "\n".join(out)
    open(os.path.join(a.results, "summary_tables.md"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
