"""Phase 3: does a previous-chunk warm start cut the Picard rounds R?

A robot asks for a new action chunk every few control steps, and consecutive observations
are similar. If the new chunk is sampled from the SAME noise, its denoising trajectory should
be close to the previous chunk's, so starting Picard from that trajectory
(picard_solve(init=<trajectory>)) instead of from the noise (init="copy") may converge in
fewer rounds. Plain Picard needs R = 5-8 at d = 10 (Phase 2), which caps it at ~1.3x.

Controlled version on our model (no robot data needed):
    observation A = make_context(cfg, seed)          previous chunk: solved with Picard (copy)
    observation B = A with prefix K/V perturbed by eps (relative, Gaussian), same noise
    new chunk    = Picard on B, init "copy" (baseline) or "warm" (A's Picard trajectory)
eps is a stand-in for "how much the scene changed"; the script reports it as what matters
for a robot: how far B's action chunk is from A's (chunk_change = rel_err(a_B, a_A)), which
can be compared with real consecutive pi0 chunks later.

Speed is predicted from Phase 3 measurements on the RTX 4000 Ada (bf16, CUDA Graphs, jobs
130290/130291): graph time of one w-state call per round plus ~26 us per round (graph
launch, update, sync: graph Picard minus "ideal" in bench_picard), against the 5.234 ms
sequential graph. This model reproduced the measured graph-Picard times within ~1%.

Usage (CPU is enough, a few minutes):
    python reference/study_warm_start.py --out results/phase3/warm_start
    python reference/study_warm_start.py --quick           # smoke test
Writes runs.csv and summary.csv and prints the summary table.
"""

import argparse
import csv
import os
import statistics
import sys
import time
from collections import defaultdict

import torch

from model import PRESETS, init_params, make_context
from picard import picard, rel_err
from sampler import sample_euler

# bench_picard [1] and [2], job 130290 (euler03, RTX 4000 Ada), bf16, data/small, median of 11.
T_CALL_MS = {1: 0.5356, 2: 0.6052, 3: 0.7250, 4: 0.7815, 5: 0.8808,
             6: 0.9961, 7: 1.0987, 8: 1.2589, 9: 1.2776, 10: 1.4489}
SEQ_GRAPH_MS = 5.234
ROUND_OVERHEAD_MS = 0.026


def predicted_ms(windows):
    return sum(T_CALL_MS[e - s] + ROUND_OVERHEAD_MS for s, e in windows)


def perturb(ctx, eps, seed):
    """Observation B: prefix K/V + eps * std * N(0, 1), everything else (noise too) shared."""
    if eps == 0:
        return dict(ctx)
    g = torch.Generator().manual_seed(seed)
    out = dict(ctx)
    for k in ("prefix_k", "prefix_v"):
        t = ctx[k]
        out[k] = t + eps * t.std() * torch.randn(t.shape, generator=g)
    return out


def run(args):
    torch.set_grad_enabled(False)
    cfg = PRESETS[args.preset]
    d = cfg.num_steps
    rows = []
    t0 = time.time()
    for wseed in args.weight_seeds:
        p = init_params(cfg, wseed)
        ctx_a = make_context(cfg, args.input_seed)
        for eps in args.eps:
            ctx_b = perturb(ctx_a, eps, seed=1000 + wseed)
            xs_a, _ = sample_euler(p, ctx_a, cfg)
            xs_b, _ = sample_euler(p, ctx_b, cfg)
            change = rel_err(xs_b[-1], xs_a[-1])
            for W in args.W:
                for tol in args.tol:
                    prev = picard(p, ctx_a, cfg, W, tol)                # the previous chunk
                    for init in ("copy", "warm"):
                        r = picard(p, ctx_b, cfg, W, tol, init=prev.xs if init == "warm" else "copy")
                        rows.append({
                            "wseed": wseed, "eps": eps, "chunk_change": change, "W": W, "tol": tol,
                            "init": init, "R": r.rounds, "nfe": r.nfe,
                            "action_err": rel_err(r.xs[-1], xs_b[-1]),
                            "pred_ms": predicted_ms(r.windows),
                            "pred_speedup": SEQ_GRAPH_MS / predicted_ms(r.windows),
                            "windows": " ".join(f"{s}-{e}" for s, e in r.windows),
                        })
            print(f"  wseed {wseed} eps {eps:g}: chunk change {change:.1e} "
                  f"({time.time() - t0:.0f}s)", file=sys.stderr)
    return rows


def summarise(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["eps"], r["W"], r["tol"], r["init"])].append(r)
    out = []
    for (eps, W, tol, init), g in sorted(groups.items()):
        out.append({
            "eps": eps, "W": W, "tol": tol, "init": init, "n": len(g),
            "chunk_change_median": statistics.median(r["chunk_change"] for r in g),
            "R_median": statistics.median(r["R"] for r in g),
            "R_max": max(r["R"] for r in g),
            "action_err_max": max(r["action_err"] for r in g),
            "pred_speedup_median": statistics.median(r["pred_speedup"] for r in g),
        })
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def print_table(summary):
    print(f"{'eps':>6} {'change':>8} {'W':>3} {'tol':>6} | {'R copy':>6} {'R warm':>6} | "
          f"{'x copy':>6} {'x warm':>6} | {'err warm':>8}")
    by = {(s["eps"], s["W"], s["tol"], s["init"]): s for s in summary}
    for (eps, W, tol, init), s in sorted(by.items()):
        if init != "copy":
            continue
        w = by[(eps, W, tol, "warm")]
        print(f"{eps:>6g} {s['chunk_change_median']:>8.1e} {W:>3} {tol:>6g} | "
              f"{s['R_median']:>6g} {w['R_median']:>6g} | "
              f"{s['pred_speedup_median']:>5.2f}x {w['pred_speedup_median']:>5.2f}x | "
              f"{w['action_err_max']:>8.1e}")
    print("R = median rounds over weight seeds; x = predicted speedup over the 5.234 ms "
          "sequential graph (RTX 4000 Ada, bf16); err warm = max action error vs sequential.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="small", choices=sorted(PRESETS))
    ap.add_argument("--weight-seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--input-seed", type=int, default=1)
    ap.add_argument("--eps", type=float, nargs="+", default=[0, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])
    ap.add_argument("--W", type=int, nargs="+", default=[2, 5, 10])
    ap.add_argument("--tol", type=float, nargs="+", default=[1e-1, 1e-2])
    ap.add_argument("--out", default=os.path.join("results", "phase3", "warm_start"))
    ap.add_argument("--quick", action="store_true", help="1 seed, 3 eps, W = 5, tol = 1e-2")
    args = ap.parse_args()
    if args.quick:
        args.weight_seeds, args.eps, args.W, args.tol = [0], [0, 1e-2, 1e-1], [5], [1e-2]
    if args.preset != "small":
        raise SystemExit("the timing model (T_CALL_MS) was measured for the small preset only")

    rows = run(args)
    summary = summarise(rows)
    if not args.quick:
        os.makedirs(args.out, exist_ok=True)
        write_csv(os.path.join(args.out, "runs.csv"), rows)
        write_csv(os.path.join(args.out, "summary.csv"), summary)
        print(f"wrote {args.out}/runs.csv, summary.csv", file=sys.stderr)
    print_table(summary)


if __name__ == "__main__":
    main()
