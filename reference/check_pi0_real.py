"""Phase 5, A3 on the REAL checkpoint: does our reference expert (model.py) equal LeRobot's pi0?

Same checks as test_pi0_match.test_matches_lerobot, but with `lerobot/pi0_libero_base` and real LIBERO frames:
  (a) one network call: our forward vs LeRobot's denoise_step at steps 0, 4, 9 (from noise)
  (b) the whole sampler: our sequential Euler vs PI0Pytorch.sample_actions, same noise
Tolerance: 1e-4 relative to the max value for fp32 weights (project rule); 5e-2 if LeRobot runs the expert
in bf16 (the dtype is printed). Exit status 1 if any check fails.

Run on Euler (needs the pi0 venv from scripts/setup_pi0_env.sh and internet for the dataset's version tag):
    sbatch scripts/run_pi0_match.sh [--num-obs 4]
NOT run locally (needs the checkpoint, PaliGemma's gated tokenizer and a GPU); the same code path was run on a
random-weight PI0Pytorch by test_pi0_match.py.
"""

import argparse
import sys

import torch

import pi0_adapter as ad
from model import forward
from sampler import sample_euler
from trained_pi0 import DATASET, DEFAULT_EPISODES, MODEL, Pi0


def rel(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--episodes", type=int, nargs="+", default=DEFAULT_EPISODES)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-obs", type=int, default=4)
    ap.add_argument("--noise-seed", type=int, default=0)
    args = ap.parse_args()

    pi0 = Pi0(args)
    policy, model = pi0.policy, pi0.policy.model
    dtype = next(model.parameters()).dtype
    tol = 1e-4 if dtype == torch.float32 else 5e-2
    print(f"LeRobot parameter dtype {dtype}, tolerance {tol:g}", flush=True)

    cfg = ad.expert_config(model)
    p = ad.params_from_lerobot(model)
    print(f"expert: width {cfg.width}, depth {cfg.depth}, mlp {cfg.mlp_dim}, heads {cfg.num_heads} x {cfg.head_dim}, "
          f"rope base {cfg.rope_base}, eps {cfg.rms_eps}, d = {cfg.num_steps}", flush=True)

    ds = pi0.ds
    n = min(args.num_obs, len(ds))
    frames = [round(i * (len(ds) - 1) / max(n - 1, 1)) for i in range(n)]
    worst, ok = 0.0, True
    for fi in frames:
        batch = pi0.pre(dict(ds[fi]))
        with torch.no_grad():
            images, img_masks = policy._preprocess_images(batch)
            from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
            lang, lang_masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
            state = policy.prepare_state(batch)
            g = torch.Generator(device=pi0.dev).manual_seed(args.noise_seed)
            noise = torch.randn(1, pi0.H, pi0.A, generator=g, device=pi0.dev)

            cache, pad = ad.prefix_cache(model, images, img_masks, lang, lang_masks)
            ctx, cfgp = ad.context_from_lerobot(model, p, cfg, cache, pad, state, noise)
            f_ref = ad.lerobot_denoise(model, cache, pad, state)

            errs = []
            for k in (0, 4, 9):
                t = ctx["times"][k].view(1).to(pi0.dev)
                want = f_ref(noise, t)[0].cpu()
                got = forward(p, ctx, cfgp, ctx["noise"], ctx["time_emb"][k])
                errs.append(rel(got, want))
            want = model.sample_actions(images, img_masks, lang, lang_masks, state, noise=noise)[0].cpu()
            xs, _ = sample_euler(p, ctx, cfgp)
            e_all = rel(xs[-1], want)
            e_real = rel(xs[-1][:, :pi0.a_real], want[:, :pi0.a_real])
        worst = max(worst, *errs, e_all)
        print(f"frame {fi:6d}: valid prefix tokens {int(pad.sum()):4d} of {pad.shape[1]}, velocity err at "
              f"steps 0/4/9 = {errs[0]:.2e} {errs[1]:.2e} {errs[2]:.2e}, sampler err all dims {e_all:.2e}, "
              f"real {pi0.a_real} dims {e_real:.2e}", flush=True)
    ok = worst < tol
    print(f"worst relative error {worst:.2e} (tolerance {tol:g}): {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
