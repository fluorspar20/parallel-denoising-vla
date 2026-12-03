"""Phase 5, part B: export the REAL pi0 (weights + per-frame context) in the format cuda/ already loads.

Output (data/pi0 by default, not in git):
    shared/                 the action expert's weights, written once (raw fp32 .bin, see export.py)
    frame_XX/               one directory per observation, loadable by `Dataset(dir)` / `Model(ds)` unchanged:
        <weights>.bin       symlinks into ../shared/
        noise, prefix_k, prefix_v, times, time_emb, rope_cos, rope_sin     (model.make_context's names)
        ref.xs, ref.vs, ref.actions, ref.step0.*   our sequential sampler on this context (as export.py)
        ref.lerobot_actions                        LeRobot's own sample_actions, [H, A] (cross-check)
        config.txt, manifest.txt                   sizes with prefix_len = n_valid + 1; extra keys:
                                                   real_action_dims, frame, n_valid, n_prefix_total
prefix_k / prefix_v hold the VLM's post-RoPE keys/values of the VALID prefix tokens plus the state token
(see pi0_adapter.py for why); prefix_len differs a little per frame (~525-533 + 1 on LIBERO).

Run on Euler:  sbatch scripts/export_pi0.sh [--num-obs 4]
The export stops if our sequential sampler differs from LeRobot's by more than the tolerance (fp32: 1e-4).
"""

import argparse
import os

import torch

import pi0_adapter as ad
from export import write_tensors
from model import Config
from sampler import sample_euler

CONTEXT_KEYS = ("noise", "prefix_k", "prefix_v", "times", "time_emb", "rope_cos", "rope_sin")


def rel(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max())


def write_weights(out, params):
    """Weights once, into out/shared; returns the manifest lines for them."""
    d = os.path.join(out, "shared")
    os.makedirs(d, exist_ok=True)
    write_tensors(d, params)
    return open(os.path.join(d, "manifest.txt")).read().splitlines()


def write_frame(out, wlines, params, ctx, cfg, extra, lerobot_actions=None):
    """One frame directory: context + our reference outputs + symlinked weights. Returns (xs, trace)."""
    fd = os.path.join(out, f"frame_{extra['index']:02d}")
    os.makedirs(fd, exist_ok=True)
    with torch.no_grad():
        trace = {}
        xs, vs = sample_euler(params, ctx, cfg, trace)
    t = {k: ctx[k] for k in CONTEXT_KEYS}
    t["ref.xs"], t["ref.vs"], t["ref.actions"] = xs, vs, xs[-1]
    for k, v in trace.items():
        t[f"ref.step0.{k}"] = v
    if lerobot_actions is not None:
        t["ref.lerobot_actions"] = lerobot_actions
    write_tensors(fd, t)
    with open(os.path.join(fd, "manifest.txt"), "a") as m:
        for line in wlines:
            name = line.split()[0]
            link = os.path.join(fd, name + ".bin")
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(os.path.join("..", "shared", name + ".bin"), link)
            m.write(line + "\n")
    with open(os.path.join(fd, "config.txt"), "w") as f:
        for k, v in cfg.to_dict().items():
            f.write(f"{k} {v}\n")
        for k, v in extra.items():
            f.write(f"{k} {v}\n")
    return xs, trace


def main():
    from trained_pi0 import DATASET, DEFAULT_EPISODES, MODEL, Pi0
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--episodes", type=int, nargs="+", default=DEFAULT_EPISODES)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-obs", type=int, default=4)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join("data", "pi0"))
    args = ap.parse_args()

    pi0 = Pi0(args)
    policy, model = pi0.policy, pi0.policy.model
    if next(model.parameters()).dtype != torch.float32:
        raise SystemExit("export expects fp32 LeRobot weights (the tolerance below is the fp32 one)")
    cfg = ad.expert_config(model)
    p = ad.params_from_lerobot(model)
    os.makedirs(args.out, exist_ok=True)
    wlines = write_weights(args.out, p)
    n_params = sum(v.numel() for v in p.values())
    print(f"weights: {len(p)} tensors, {n_params / 1e6:.0f}M parameters -> {args.out}/shared", flush=True)

    ds = pi0.ds
    n = min(args.num_obs, len(ds))
    frames = [round(i * (len(ds) - 1) / max(n - 1, 1)) for i in range(n)]
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    worst = 0.0
    for idx, fi in enumerate(frames):
        batch = pi0.pre(dict(ds[fi]))
        with torch.no_grad():
            images, img_masks = policy._preprocess_images(batch)
            lang, lang_masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
            state = policy.prepare_state(batch)
            g = torch.Generator(device=pi0.dev).manual_seed(args.noise_seed)
            noise = torch.randn(1, pi0.H, pi0.A, generator=g, device=pi0.dev)
            cache, pad = ad.prefix_cache(model, images, img_masks, lang, lang_masks)
            ctx, cfgp = ad.context_from_lerobot(model, p, cfg, cache, pad, state, noise)
            want = model.sample_actions(images, img_masks, lang, lang_masks, state, noise=noise)[0].cpu()
        extra = dict(index=idx, frame=fi, real_action_dims=pi0.a_real, n_valid=int(pad.sum()),
                     n_prefix_total=pad.shape[1])
        xs, _ = write_frame(args.out, wlines, p, ctx, cfgp, extra, want)
        e = rel(xs[-1], want)
        worst = max(worst, e)
        print(f"frame_{idx:02d} (dataset frame {fi}): prefix_len {cfgp.prefix_len}, ours vs LeRobot "
              f"sampler rel err {e:.2e}", flush=True)
    ok = worst < 1e-4
    print(f"worst {worst:.2e} (tolerance 1e-4): {'PASS' if ok else 'FAIL'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
