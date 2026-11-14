"""Sequential Euler sampler: the baseline that Picard (Phase 2/3) must reproduce.

Flow matching in pi0 convention: t goes 1 (pure noise) -> 0 (clean action).
    x_{k+1} = x_k + dt * f(x_k, t_k),   dt = -1/d,   t_k = 1 - k/d
Each step needs x_k from the previous step, hence d network calls in sequence.

Unrolled, x_k = x_0 + dt * sum_{j<k} f(x_j, t_j): a prefix sum over steps.
That identity is exactly what Picard iteration parallelises.
"""

import torch

from model import forward


def sample_euler(p, ctx, cfg, trace=None):
    """Returns (xs [d+1, H, A], vs [d, H, A]). xs[-1] is the generated action chunk.

    `trace` (optional dict) records intermediate activations of the first call only.
    """
    d = cfg.num_steps
    dt = -1.0 / d
    x = ctx["noise"]
    xs, vs = [x], []
    for k in range(d):
        v = forward(p, ctx, cfg, x, ctx["time_emb"][k], trace if k == 0 else None)
        x = x + dt * v
        xs.append(x)
        vs.append(v)
    return torch.stack(xs), torch.stack(vs)
