"""Phase 2 warm-start experiment: start Picard from the previous action chunk instead of from noise.

A robot calls the policy again every `gap` frames (LIBERO records 10 frames/s). Consecutive
observations change little, so the previous call's result is a natural first guess. We reuse the
same noise x0 on every call (our choice; it keeps consecutive calls comparable) and compare four
initial guesses for the call at frame j = i + gap, built from the sequential trajectory at frame i:

  cold               every state = x0 (the Phase 2 baseline, init="copy")
  prev_traj          the previous call's full denoising trajectory
  prev_interp        straight line from noise to the previous action chunk a_prev:
                     x_k = t_k * x0 + (1 - t_k) * a_prev   (exact if the flow were perfectly straight)
  prev_interp_shift  the same line towards a_prev shifted by `gap` actions (the robot has already
                     executed them), the tail padded with the last action

For each guess we record R, the predicted speedup (Phase 1 c(W)), the final action error vs the
sequential answer at frame j, and how far the guess's action is from that answer.

Backends:
  --backend pi0    trained pi0 on LIBERO (GPU; Euler: sbatch scripts/run_pi0_warmstart.sh)
  --backend small  our random-weight reference model with a slowly drifting prefix as a stand-in
                   "episode" (CPU, seconds): a smoke test of the pipeline, not a result
Summarise an existing CSV (no GPU, no lerobot):  python reference/warmstart.py --summarise --out DIR
"""

import argparse
import csv
import dataclasses
import os
import statistics
import time
from collections import defaultdict

import torch

from picard import picard_solve, rel_err as rel, velocities
from study_convergence import predicted_speedup

INITS = ["cold", "prev_traj", "prev_interp", "prev_interp_shift"]
FIELDS = ["backend", "anchor", "frame_prev", "frame", "episode", "gap", "noise_seed", "d", "init", "rule",
          "W", "tol", "R", "nfe", "action_err", "action_err_real", "guess_err", "chunk_change",
          "speedup_pred", "windows"]
DEFAULT_RULE = "all:1"   # dims:confirm. dims = all (32) or real (pi0's 7); confirm = rounds in a row


def parse_rule(rule, a_real):
    """'all:1' / 'real:2' -> (err_dims, confirm) for picard_solve."""
    dims, confirm = rule.split(":")
    if dims not in ("all", "real"):
        raise ValueError(f"rule {rule!r}: dims must be 'all' or 'real'")
    return (None if dims == "all" else slice(0, a_real)), int(confirm)


def warm_inits(xs_prev, x0, d, gap):
    """Initial trajectories [d+1, H, A] for the next call, built from the previous call's trajectory."""
    a_prev = xs_prev[-1]
    H = a_prev.shape[0]
    g = min(gap, H)
    shifted = torch.cat([a_prev[g:], a_prev[-1:].expand(g, -1)])
    t = (1.0 + torch.arange(d + 1, dtype=x0.dtype, device=x0.device) * (-1.0 / d)).view(-1, 1, 1)

    def line(a):
        return t * x0 + (1 - t) * a
    return {"prev_traj": xs_prev.clone(), "prev_interp": line(a_prev), "prev_interp_shift": line(shifted)}


def run_case(f, x0, d, seq, inits, Ws, tols, a_real, init_names=INITS, rules=(DEFAULT_RULE,)):
    """All (init, rule, W, tol) Picard runs for one observation. Returns row dicts (without metadata)."""
    rows = []
    for name in init_names:
        init = "copy" if name == "cold" else inits[name]
        guess_action = x0 if name == "cold" else init[-1]
        guess_err = rel(guess_action, seq.xs[-1])
        for rule in rules:
            err_dims, confirm = parse_rule(rule, a_real)
            for W in [w for w in Ws if w <= d]:
                for tol in tols:
                    r = picard_solve(f, x0, d, W, tol, init=init, confirm=confirm, err_dims=err_dims)
                    rows.append({
                        "init": name, "rule": rule, "W": W, "tol": tol, "R": r.rounds, "nfe": r.nfe,
                        "action_err": rel(r.xs[-1], seq.xs[-1]),
                        "action_err_real": rel(r.xs[-1, :, :a_real], seq.xs[-1, :, :a_real]),
                        "guess_err": guess_err,
                        "speedup_pred": predicted_speedup(d, r.windows),
                        "windows": " ".join(f"{s}-{e}" for s, e in r.windows),
                    })
    return rows


# ---------------------------------------------------------------- backends

class SmallBackend:
    """Random-weight reference model; an "episode" is a prefix K/V that drifts a little per frame."""

    name = "small"

    def __init__(self, args, episode_len=200, drift=0.005):
        from model import PRESETS, init_params, make_context
        torch.set_grad_enabled(False)
        self.cfg = dataclasses.replace(PRESETS[args.preset], num_steps=max(args.d))
        self.p = init_params(self.cfg, 0)
        self.base = make_context(self.cfg, 1)
        g = torch.Generator().manual_seed(7)
        self.dk = torch.randn(self.base["prefix_k"].shape, generator=g)
        self.dv = torch.randn(self.base["prefix_v"].shape, generator=g)
        self.episode_len, self.drift = episode_len, drift
        self.n_frames = 4 * episode_len
        self.a_real = min(7, self.cfg.action_dim)   # mimic pi0: 7 real dims, the rest padding

    def episode(self, i):
        return i // self.episode_len

    def solve(self, i, noise_seed, d):
        cfg = dataclasses.replace(self.cfg, num_steps=d)
        from model import make_context
        ctx = make_context(cfg, 1)          # time embedding for this d; prefix from base + drift
        s = self.drift * (i % self.episode_len)
        ctx["prefix_k"] = self.base["prefix_k"] + s * self.dk
        ctx["prefix_v"] = self.base["prefix_v"] + s * self.dv
        x0 = torch.randn(cfg.horizon, cfg.action_dim, generator=torch.Generator().manual_seed(noise_seed))

        def f(x, ks):
            return velocities(self.p, ctx, cfg, x, ks)
        return f, x0, picard_solve(f, x0, d, 1, 0.0)


class Pi0Backend:
    """Trained pi0 via trained_pi0.Pi0 (hooked LeRobot sampler, weight check, self-check)."""

    name = "pi0"

    def __init__(self, args):
        from trained_pi0 import Pi0
        self.pi0 = Pi0(args)
        self.n_frames = len(self.pi0.ds)
        self.a_real = self.pi0.a_real
        self._items = {}

    def _item(self, i):
        if i not in self._items:
            if len(self._items) > 8:
                self._items.clear()
            self._items[i] = self.pi0.ds[i]
        return self._items[i]

    def episode(self, i):
        return self.pi0.episode_of(self._item(i))

    def solve(self, i, noise_seed, d):
        fn, x0, actions = self.pi0.denoise_fn(self._item(i), noise_seed)
        f = self.pi0.velocity(fn, d)
        return f, x0, self.pi0.sequential(f, x0, d, actions)


# ---------------------------------------------------------------- experiment

def run(args):
    be = SmallBackend(args) if args.backend == "small" else Pi0Backend(args)
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "warmstart.csv")
    new = not os.path.exists(path)
    fh = open(path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        w.writeheader()

    max_gap = max(args.gaps)
    last = be.n_frames - 1 - max_gap
    anchors = [round(k * last / max(args.n_anchors - 1, 1)) for k in range(args.n_anchors)]
    for a_i, i in enumerate(anchors):
        if time.time() - t0 > args.time_limit * 60:
            print(f"time limit reached after {a_i} anchors; results so far are saved", flush=True)
            break
        ep = be.episode(i)
        for ns in args.noise_seeds:
            for d in args.d:
                _, x0_prev, seq_prev = be.solve(i, ns, d)
                for gap in args.gaps:
                    j = i + gap
                    if be.episode(j) != ep:
                        continue      # next call would be in another episode
                    f, x0, seq = be.solve(j, ns, d)
                    assert torch.equal(x0, x0_prev), "the same noise seed must give the same x0"
                    inits = warm_inits(seq_prev.xs, x0, d, gap)
                    change = rel(seq.xs[-1], seq_prev.xs[-1])
                    for r in run_case(f, x0, d, seq, inits, args.W, args.tol, be.a_real,
                                      init_names=args.inits, rules=args.rules):
                        r.update({"backend": be.name, "anchor": a_i, "frame_prev": i, "frame": j,
                                  "episode": ep, "gap": gap, "noise_seed": ns, "d": d,
                                  "chunk_change": change})
                        for k in ("action_err", "action_err_real", "guess_err", "chunk_change"):
                            r[k] = f"{r[k]:.3e}"
                        r["speedup_pred"] = f"{r['speedup_pred']:.4f}"
                        w.writerow(r)
                    fh.flush()
                    print(f"anchor {a_i + 1}/{len(anchors)} frame {i}->{j} (gap {gap}, d={d}): "
                          f"chunk change {change:.2e}  ({time.time() - t0:.0f}s)", flush=True)
    fh.close()
    print(f"done -> {path}", flush=True)
    summarise(args.out)


# ---------------------------------------------------------------- summary

def summarise(out, target=1e-2):
    """warmstart.csv -> summary.csv, tables and plots.

    Per-tolerance tables (best W by median speedup) for the default stopping rule, and a "safe"
    table for every rule: the best median speedup over (W, tol) whose WORST-case error on the
    real action dims stays <= target. (W and tol are chosen on the same data they are reported
    on, so the safe numbers are slightly optimistic; more seeds/frames would tighten them.)
    """
    with open(os.path.join(out, "warmstart.csv")) as fh:
        rows = list(csv.DictReader(fh))
    groups = defaultdict(list)
    for r in rows:
        rule = r.get("rule") or DEFAULT_RULE          # CSVs from before the rule column
        groups[(int(r["d"]), int(r["gap"]), r["init"], rule, int(r["W"]), float(r["tol"]))].append(r)
    summ = []
    for (d, gap, init, rule, W, tol), g in sorted(groups.items()):
        med = lambda k: statistics.median(float(x[k]) for x in g)   # noqa: E731
        summ.append({"d": d, "gap": gap, "init": init, "rule": rule, "W": W, "tol": tol, "n": len(g),
                     "R_median": med("R"), "R_max": max(int(x["R"]) for x in g),
                     "speedup_pred_median": med("speedup_pred"),
                     "speedup_pred_min": min(float(x["speedup_pred"]) for x in g),
                     "action_err_median": med("action_err"),
                     "action_err_real_median": med("action_err_real"),
                     "action_err_real_max": max(float(x["action_err_real"]) for x in g),
                     "guess_err_median": med("guess_err"), "chunk_change_median": med("chunk_change")})
    with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summ[0]))
        wr.writeheader()
        wr.writerows(summ)

    ds = sorted({s["d"] for s in summ})
    gaps = sorted({s["gap"] for s in summ})
    tols = sorted({s["tol"] for s in summ}, reverse=True)
    inits = [i for i in INITS if any(s["init"] == i for s in summ)]
    rules = sorted({s["rule"] for s in summ}, key=lambda r: (r.split(":")[0] != "all", r))
    n_obs = len({(r["anchor"], r["gap"], r["noise_seed"], r["d"]) for r in rows})
    print(f"{n_obs} (anchor, gap) cases -> {out}/summary.csv")

    # best W per (d, gap, init, tol) by median predicted speedup, default rule
    best = {}
    for s in summ:
        if s["rule"] != DEFAULT_RULE:
            continue
        k = (s["d"], s["gap"], s["init"], s["tol"])
        if k not in best or s["speedup_pred_median"] > best[k]["speedup_pred_median"]:
            best[k] = s
    if best:
        for d in ds:
            for tol in tols:
                print(f"\nrule {DEFAULT_RULE}, d = {d}, tol = {tol:g}: best W -> median R "
                      f"(predicted speedup) [median action err]")
                print(f"{'gap':>4} {'change':>8} | " + " | ".join(f"{i:>24}" for i in inits))
                for gap in gaps:
                    cells = []
                    for init in inits:
                        b = best.get((d, gap, init, tol))
                        cells.append(" " * 24 if b is None else
                                     f"W={b['W']:<2} R={b['R_median']:<4g}{b['speedup_pred_median']:.2f}x "
                                     f"[{b['action_err_median']:.0e}]".rjust(24))
                    ch = best.get((d, gap, inits[0], tol))
                    print(f"{gap:>4} {ch['chunk_change_median'] if ch else float('nan'):>8.1e} | "
                          + " | ".join(cells))

    # safe: best median speedup with worst-case real-dim error <= target, per (d, rule, init, gap)
    safe = {}
    for s in summ:
        if s["action_err_real_max"] > target:
            continue
        k = (s["d"], s["rule"], s["init"], s["gap"])
        if k not in safe or s["speedup_pred_median"] > safe[k]["speedup_pred_median"]:
            safe[k] = s
    for d in ds:
        print(f"\nSAFE, d = {d}: best median speedup with worst-case real-dim action error <= {target:g}")
        print("  cell = speedup (W, tol) R median/max [worst real err];  rule = dims:confirm")
        print(f"{'init':>17} {'rule':>6} | " + " | ".join(f"{'gap ' + str(g):>30}" for g in gaps))
        for init in inits:
            for rule in rules:
                cells = []
                for gap in gaps:
                    b = safe.get((d, rule, init, gap))
                    cells.append(f"{'none meets target':>30}" if b is None else
                                 f"{b['speedup_pred_median']:.2f}x (W={b['W']}, {b['tol']:g}) "
                                 f"R {b['R_median']:g}/{b['R_max']} [{b['action_err_real_max']:.0e}]".rjust(30))
                print(f"{init:>17} {rule:>6} | " + " | ".join(cells))
    try:
        if best:
            plot(best, out, ds, gaps, tols, inits)
        if len(rules) > 1:
            plot_safe(safe, out, ds, gaps, inits, rules, target)
    except ImportError as e:
        print(f"plots skipped ({e}); run --summarise locally to draw them")


SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # reference palette slots 1-4 (light)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _gap_figure(series, gaps, title, path):
    """One line chart: x = gap (categorical), one line per (label, ys); break-even at 1.0."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    xs = list(range(len(gaps)))
    for c, (label, ys) in enumerate(series):
        ax.plot(xs, ys, color=SERIES[c], linewidth=2, marker="o", markersize=5, label=label)
    ax.axhline(1.0, color=INK2, linewidth=1, linestyle="--")
    ax.annotate("break-even", (0, 1.0), xycoords=("axes fraction", "data"), xytext=(4, -10),
                textcoords="offset points", ha="left", fontsize=8, color=INK2)
    ax.set_xticks(xs, [str(g) for g in gaps])
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("frames between calls (gap)", color=INK2)
    ax.set_ylabel("d / sum c(W)  (upper bound)", color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot(best, out, ds, gaps, tols, inits):
    d = 10 if 10 in ds else ds[0]
    for tol in tols:
        series = [(init, [best[(d, g, init, tol)]["speedup_pred_median"] if (d, g, init, tol) in best
                          else float("nan") for g in gaps]) for init in inits]
        _gap_figure(series, gaps, f"Warm start: predicted speedup, best W (d = {d}, tol = {tol:g})",
                    os.path.join(out, f"speedup_vs_gap_tol{tol:g}.png"))


def plot_safe(safe, out, ds, gaps, inits, rules, target):
    d = 10 if 10 in ds else ds[0]
    for init in inits:
        # missing = no (W, tol) met the target: plotted at 1.0 (fall back to sequential)
        series = [(f"rule {rule}", [safe[(d, rule, init, g)]["speedup_pred_median"]
                                    if (d, rule, init, g) in safe else 1.0 for g in gaps])
                  for rule in rules[:len(SERIES)]]
        _gap_figure(series, gaps, f"{init}: best speedup with worst real-dim error <= {target:g}",
                    os.path.join(out, f"safe_speedup_vs_gap_{init}.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="pi0", choices=["pi0", "small"])
    ap.add_argument("--preset", default="small", help="model preset for --backend small")
    ap.add_argument("--model", default="lerobot/pi0_libero_base")
    ap.add_argument("--dataset", default="lerobot/libero")
    ap.add_argument("--episodes", type=int, nargs="+", default=list(range(0, 1600, 100)))
    ap.add_argument("--n-anchors", type=int, default=8, help="previous-call frames to start from")
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 5, 10, 25, 50])
    ap.add_argument("--noise-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--d", type=int, nargs="+", default=[10])
    ap.add_argument("--W", type=int, nargs="+", default=[2, 3, 5, 10])
    ap.add_argument("--tol", type=float, nargs="+", default=[1e-1, 3e-2, 1e-2, 1e-3])
    ap.add_argument("--inits", nargs="+", default=INITS, choices=INITS)
    ap.add_argument("--rules", nargs="+", default=[DEFAULT_RULE],
                    help="stopping rules dims:confirm, dims = all|real, e.g. all:1 all:2 real:1 real:2")
    ap.add_argument("--target", type=float, default=1e-2,
                    help="worst-case real-dim action error allowed in the SAFE table")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--time-limit", type=float, default=35.0, help="minutes (Euler jobs are 45 min)")
    ap.add_argument("--out", default=None, help="default results/phase2/<backend>_warmstart")
    ap.add_argument("--summarise", action="store_true", help="only summarise <out>/warmstart.csv")
    args = ap.parse_args()
    for rule in args.rules:
        parse_rule(rule, 7)          # fail fast on a typo, before loading a 14 GB model
    args.out = args.out or os.path.join("results", "phase2", f"{'pi0_libero' if args.backend == 'pi0' else 'small'}_warmstart")
    if args.summarise:
        summarise(args.out, args.target)
    else:
        run(args)


if __name__ == "__main__":
    main()
