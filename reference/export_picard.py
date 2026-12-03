"""Export Picard reference trajectories (round by round) for validating the CUDA Picard sampler.

Run export.py first; this adds tensors to the same directory and manifest:
    python reference/export.py --preset small
    python reference/export_picard.py --preset small --W 5 --tol 1e-2

Added tensors (raw fp32, same format as export.py), with tag = "W<W>":
    ref.picard.<tag>.snapshots  [R, d+1, H, A]  trajectory after each round
    ref.picard.<tag>.windows    [R, 2]          window (s, e) evaluated in each round
    ref.picard.<tag>.errs       [R, W]          per-step change err_k, k = s+1..e (-1 = padding)
    ref.picard.<tag>.xs         [d+1, H, A]     final trajectory
and picard_<tag>.txt with W, tol, init, R.
"""

import argparse
import os

import numpy as np
import torch

from export import read_tensor
from dataclasses import fields

from model import PRESETS, Config, init_params, make_context
from picard import picard, rel_err


def append_tensors(out_dir, tensors):
    """Write .bin files and add/replace their lines in manifest.txt."""
    path = os.path.join(out_dir, "manifest.txt")
    with open(path) as f:
        lines = [ln for ln in f if ln.split()[0] not in tensors]
    for name, t in tensors.items():
        arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
        arr.astype("<f4").tofile(os.path.join(out_dir, name + ".bin"))
        lines.append(f"{name} {arr.ndim} {' '.join(str(s) for s in arr.shape)}\n")
    with open(path, "w") as f:
        f.writelines(lines)


def read_config(out_dir):
    with open(os.path.join(out_dir, "config.txt")) as f:
        return dict(ln.split() for ln in f if ln.strip())


CONTEXT_KEYS = ("noise", "prefix_k", "prefix_v", "times", "time_emb", "rope_cos", "rope_sin")


def load_exported(out):
    """Params, context and Config of a directory written by export_pi0.py (real weights).
    Nothing is regenerated from seeds: everything is read back from the .bin files."""
    conf = read_config(out)
    names = {f.name: f.type for f in fields(Config)}
    cfg = Config(**{k: (int(conf[k]) if names[k] in (int, "int") else float(conf[k])) for k in names})
    p, ctx = {}, {}
    for ln in open(os.path.join(out, "manifest.txt")):
        name, nd, *shape = ln.split()
        if name.startswith("ref."):
            continue
        t = torch.from_numpy(read_tensor(out, name, tuple(int(x) for x in shape[:int(nd)])).copy())
        (ctx if name in CONTEXT_KEYS else p)[name] = t
    return p, ctx, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="small", choices=sorted(PRESETS))
    ap.add_argument("--data", default=None, help="dataset dir written by export.py (default data/<preset>)")
    ap.add_argument("--real", action="store_true",
                    help="--data is a frame_XX directory from export_pi0.py: read weights/context back from it")
    ap.add_argument("--W", type=int, required=True)
    ap.add_argument("--tol", type=float, required=True)
    ap.add_argument("--init", default="copy", choices=["copy", "extrapolate"])
    args = ap.parse_args()
    out = args.data or os.path.join("data", args.preset)
    if not os.path.exists(os.path.join(out, "manifest.txt")):
        raise SystemExit(f"{out}/manifest.txt not found: run export.py --preset {args.preset} first")

    if args.real:
        p, ctx, cfg = load_exported(out)
    else:
        conf = read_config(out)
        cfg = PRESETS[args.preset]
        if int(conf["num_steps"]) != cfg.num_steps:
            raise SystemExit("dataset was exported with a different d; re-run export.py")
        p = init_params(cfg, int(conf["weight_seed"]))
        ctx = make_context(cfg, int(conf["input_seed"]))

    # Same seeds must give the same model as the exported one.
    ref_actions = torch.from_numpy(read_tensor(out, "ref.actions", (cfg.horizon, cfg.action_dim)))
    with torch.no_grad():
        r = picard(p, ctx, cfg, args.W, args.tol, init=args.init, record=True)

    errs = torch.full((r.rounds, args.W), -1.0)
    for i, e in enumerate(r.errs):
        errs[i, :e.numel()] = e
    tag = f"W{args.W}"
    append_tensors(out, {
        f"ref.picard.{tag}.snapshots": torch.stack(r.snapshots),
        f"ref.picard.{tag}.windows": torch.tensor(r.windows, dtype=torch.float32),
        f"ref.picard.{tag}.errs": errs,
        f"ref.picard.{tag}.xs": r.xs,
    })
    with open(os.path.join(out, f"picard_{tag}.txt"), "w") as f:
        f.write(f"W {args.W}\ntol {args.tol}\ninit {args.init}\nrounds {r.rounds}\nnfe {r.nfe}\n")

    err = rel_err(r.xs[-1], ref_actions)
    print(f"{args.preset}: W={args.W} tol={args.tol:g} init={args.init} -> R={r.rounds}, "
          f"windows={r.windows}, action err vs sequential={err:.2e}  -> {out}/")
    back = read_tensor(out, f"ref.picard.{tag}.xs", tuple(r.xs.shape))
    assert np.array_equal(back, r.xs.numpy()), "round-trip mismatch"


if __name__ == "__main__":
    main()
