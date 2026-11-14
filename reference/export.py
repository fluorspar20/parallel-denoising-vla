"""Export weights, inputs and reference outputs as raw .bin files for the CUDA code.

Usage (no GPU needed; runs on CPU):
    python reference/export.py --preset small --out data/small

Output directory layout:
    config.txt     "key value" per line (model sizes, seeds)
    manifest.txt   one line per tensor: "<name> <ndim> <dim0> <dim1> ..."
    <name>.bin     raw little-endian float32, row-major (C order), no header

Tensor names:
    weights        as in model.init_params, e.g. layers.0.wq
    inputs         noise, prefix_k, prefix_v, times, time_emb, rope_cos, rope_sin
    ref.xs, ref.vs full sequential trajectory  [d+1, H, A], [d, H, A]
    ref.actions    final action chunk           [H, A]
    ref.step0.*    intermediate activations of the first network call (per-kernel tests)
"""

import argparse
import os

import numpy as np
import torch

from model import PRESETS, init_params, make_context
from sampler import sample_euler


def write_tensors(out_dir, tensors):
    with open(os.path.join(out_dir, "manifest.txt"), "w") as m:
        for name, t in tensors.items():
            arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
            arr.astype("<f4").tofile(os.path.join(out_dir, name + ".bin"))
            m.write(f"{name} {arr.ndim} {' '.join(str(s) for s in arr.shape)}\n")


def read_tensor(out_dir, name, shape):
    return np.fromfile(os.path.join(out_dir, name + ".bin"), dtype="<f4").reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="small", choices=sorted(PRESETS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--weight-seed", type=int, default=0)
    ap.add_argument("--input-seed", type=int, default=1)
    args = ap.parse_args()
    out = args.out or os.path.join("data", args.preset)
    os.makedirs(out, exist_ok=True)

    cfg = PRESETS[args.preset]
    params = init_params(cfg, args.weight_seed)
    ctx = make_context(cfg, args.input_seed)

    with torch.no_grad():
        trace = {}
        xs, vs = sample_euler(params, ctx, cfg, trace)

        # Same computation in float64 on identical (fp32-valued) inputs.
        # The fp32-vs-fp64 gap is the rounding-error floor: a correct CUDA fp32
        # implementation should land at roughly this distance from ref, not 0.
        p64 = {k: v.double() for k, v in params.items()}
        c64 = {k: v.double() for k, v in ctx.items()}
        xs64, vs64 = sample_euler(p64, c64, cfg)

    tensors = dict(params)
    tensors.update(ctx)
    tensors["ref.xs"] = xs
    tensors["ref.vs"] = vs
    tensors["ref.actions"] = xs[-1]
    for k, v in trace.items():
        tensors[f"ref.step0.{k}"] = v
    write_tensors(out, tensors)

    with open(os.path.join(out, "config.txt"), "w") as f:
        for k, v in cfg.to_dict().items():
            f.write(f"{k} {v}\n")
        f.write(f"weight_seed {args.weight_seed}\ninput_seed {args.input_seed}\n")

    # ---------------- report ----------------
    n_params = sum(v.numel() for v in params.values())
    print(f"preset={args.preset}  params={n_params/1e6:.2f}M  "
          f"weights={n_params*4/2**20:.1f} MiB (fp32)  -> {out}/")
    print("activation std per layer (should stay O(1); NaN/inf means a bug):")
    for l in range(cfg.depth):
        print(f"  layer{l:2d}.out std={trace[f'layer{l}.out'].std():.3f}")

    def rel(a, b):
        return ((a.double() - b).abs().max() / b.abs().max()).item()
    print(f"fp32 vs fp64  step-0 velocity  max rel err = {rel(vs[0], vs64[0]):.2e}")
    print(f"fp32 vs fp64  final actions    max rel err = {rel(xs[-1], xs64[-1]):.2e}")

    # Round-trip check: what CUDA will read back is what we computed.
    back = read_tensor(out, "ref.actions", tuple(xs[-1].shape))
    assert np.array_equal(back, xs[-1].numpy()), "round-trip mismatch"
    assert torch.isfinite(xs).all(), "non-finite values in trajectory"
    print("round-trip OK")


if __name__ == "__main__":
    main()
