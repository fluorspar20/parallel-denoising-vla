"""Export weights, inputs and reference outputs as raw little-endian float32 .bin + manifest.json.

Usage: python python/export.py [--out data] [--hidden 512 --layers 6 ...]
Every tensor is written C-contiguous. Linear weights are [in, out]. Per-layer weights are named layer{i}.<name>.
"""
import argparse, json, os, time
import numpy as np
import torch
from ref_model import Config, build_model, make_inputs
from sampler_ref import sample_sequential


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    for k, v in Config().__dict__.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args()
    c = Config(**{k: getattr(a, k) for k in Config().__dict__})
    os.makedirs(a.out, exist_ok=True)

    model = build_model(c, a.seed)
    state, noise, k_pre, v_pre = make_inputs(c, a.seed)
    final, xs, vs = sample_sequential(model, noise, state, k_pre, v_pre, record=True)
    v0, acts = model.velocity(noise, 1.0, state, k_pre, v_pre, return_acts=True)

    tensors = {}
    for n, p in model.named_parameters():
        n = n.replace("layers.", "layer")
        tensors["w." + n] = p.detach()
    tensors.update({"in.state": state, "in.noise": noise})
    for i in range(c.layers):
        tensors[f"in.k_pre{i}"], tensors[f"in.v_pre{i}"] = k_pre[i], v_pre[i]
    tensors.update({"ref.final": final, "ref.xs": xs, "ref.vs": vs, "ref.v0": v0})
    for n, t in acts.items():
        tensors["ref.act_" + n] = t

    manifest = {"config": c.__dict__, "tensors": {}}
    for n, t in tensors.items():
        arr = t.detach().contiguous().float().numpy()
        arr.astype("<f4").tofile(os.path.join(a.out, n + ".bin"))
        manifest["tensors"][n] = list(arr.shape)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    with open(os.path.join(a.out, "config.txt"), "w") as f:  # "key value" lines, read by the C++ loader
        for k, v in c.__dict__.items():
            f.write(f"{k} {v!r}\n")

    # secondary baseline: PyTorch eager latency
    for _ in range(3): sample_sequential(model, noise, state, k_pre, v_pre)
    ts = []
    for _ in range(20):
        t0 = time.perf_counter(); sample_sequential(model, noise, state, k_pre, v_pre); ts.append(time.perf_counter() - t0)
    print(f"exported {len(tensors)} tensors to {a.out}; pytorch(cpu, eager) median {np.median(ts)*1e3:.2f} ms/chunk")


if __name__ == "__main__":
    main()
