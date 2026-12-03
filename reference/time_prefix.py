"""Phase 5, D4 (Amdahl): how much of one pi0 action chunk is the denoising loop?

Times, on the GPU this runs on (printed; only comparable to other runs on the same card):
  prefix   PaliGemma on images + language (runs once per chunk)      ad.prefix_cache
  expert   10 Euler steps of LeRobot's own expert (denoise loop)     m.sample_actions minus prefix
  total    m.sample_actions
fp32 (as loaded) and bf16 autocast (weight-cast cache off: a cached bf16 copy does not fit next to fp32 on 20 GB,
so the bf16 numbers include the per-call weight casts, in prefix and expert alike). The expert's share bounds what any denoising speedup can give:
  chunk speedup = 1 / ((1 - f) + f / s),  f = expert share, s = denoising speedup.
LeRobot's PyTorch kernels are not our CUDA ones: this gives the SHARE, not the absolute time of our expert.
    sbatch scripts/run_phase5_timing.sh   (or via scripts/run_phase5_all.sh)
"""

import argparse
import statistics
import time

import torch

import pi0_adapter as ad
from trained_pi0 import DATASET, DEFAULT_EPISODES, MODEL, Pi0


def timeit(fn, n):
    fn(); fn()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter()
        fn()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--episodes", type=int, nargs="+", default=DEFAULT_EPISODES)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-obs", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=7)
    args = ap.parse_args()
    pi0 = Pi0(args)
    policy, model = pi0.policy, pi0.policy.model
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    ds = pi0.ds
    n = min(args.num_obs, len(ds))
    frames = [round(i * (len(ds) - 1) / max(n - 1, 1)) for i in range(n)]
    print("mode,frame,prefix_ms,total_ms,expert_ms,expert_share")
    for mode in ("fp32", "bf16"):
        for fi in frames:
            batch = pi0.pre(dict(ds[fi]))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16"), cache_enabled=False):
                images, img_masks = policy._preprocess_images(batch)
                lang, lang_masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
                state = policy.prepare_state(batch)
                g = torch.Generator(device=pi0.dev).manual_seed(0)
                noise = torch.randn(1, pi0.H, pi0.A, generator=g, device=pi0.dev)
                torch.cuda.empty_cache()
                pre = timeit(lambda: ad.prefix_cache(model, images, img_masks, lang, lang_masks), args.repeats)
                tot = timeit(lambda: model.sample_actions(images, img_masks, lang, lang_masks, state, noise=noise),
                             args.repeats)
            # note: prefix_cache here uses eager attention and builds the cache like sample_actions does
            print(f"{mode},{fi},{pre:.1f},{tot:.1f},{tot - pre:.1f},{(tot - pre) / tot:.3f}", flush=True)


if __name__ == "__main__":
    main()
