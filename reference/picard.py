"""Picard (parallel-in-time) sampler with a sliding window: the Phase 2 reference.

The sequential Euler sampler (sampler.py) computes
    x_{k+1} = x_k + dt * f(x_k, t_k),        k = 0 .. d-1,  dt = -1/d
Unrolled from any exact state x_s this is a prefix sum:
    x_k = x_s + dt * sum_{j=s}^{k-1} f(x_j, t_j)
Picard iteration guesses the states, evaluates f on a whole window of them in ONE
batched network call, rebuilds the states with a cumulative sum, and repeats.

One round, with window start s (x_0..x_s are final) and window end e = min(s+W, d):
  1. initialise any state in (filled, e] that no round has produced yet ("stale")
  2. v_j = f(x_j, t_j) for j in [s, e)                     <- one batched call, W states
  3. x_k^new = x_s + dt * cumsum(v)  for k in (s, e]       <- the prefix sum (scan)
  4. err_k = max|x_k^new - x_k^old| / scale                <- the reduction
  5. m = first k in (s, e] with err_k > tol (e+1 if none). x_m^new only used inputs
     x_s..x_{m-1}, which all stopped changing, so x_0..x_m are final: s <- min(m, e).
     Stricter variants: `confirm` = c requires err_k <= tol in c rounds in a row, and
     `err_dims` measures err_k on chosen action dims only (e.g. pi0's 7 real ones).
x_{s+1}^new is computed from the final x_s, so s advances by at least 1 per round and
Picard needs at most d rounds; with W = 1 it is exactly the sequential sampler.

R = number of rounds = number of batched network calls, including the last round that
only confirms convergence. See PLAN.md, "Definitions".
"""

from dataclasses import dataclass, field

import torch
from torch.func import vmap

from model import forward


def velocities(p, ctx, cfg, x, ks, batched=True):
    """One batched network call: f(x[i], t_{ks[i]}) for every stacked state.

    x: [n, H, A], ks: step indices [n]. Returns [n, H, A].
    batched=True stacks the states with vmap (one call, as the CUDA code does);
    batched=False loops over them (same maths, used to test the batched path).
    """
    temb = ctx["time_emb"][ks]
    if batched:
        return vmap(lambda xi, ti: forward(p, ctx, cfg, xi, ti))(x, temb)
    return torch.stack([forward(p, ctx, cfg, x[i], temb[i]) for i in range(x.shape[0])])


@dataclass
class PicardResult:
    xs: torch.Tensor                  # [d+1, H, A] final trajectory; xs[-1] is the action chunk
    rounds: int                       # R
    nfe: int                          # network evaluations = sum of window sizes
    windows: list = field(default_factory=list)   # (s, e) per round
    errs: list = field(default_factory=list)      # err_k for k in (s, e], per round
    snapshots: list = field(default_factory=list) # xs after each round (if record=True)
    converged: bool = True            # False if max_rounds stopped it early


def picard(p, ctx, cfg, W, tol, init="copy", max_rounds=None, scale=None,
           batched=True, record=False, confirm=1, err_dims=None):
    """Run sliding-window Picard on our reference model. Returns a PicardResult.
    See picard_solve for the arguments."""
    def f(x, ks):
        return velocities(p, ctx, cfg, x, ks, batched)
    return picard_solve(f, ctx["noise"], cfg.num_steps, W, tol, init, max_rounds, scale, record,
                        confirm, err_dims)


def picard_solve(f, x0, d, W, tol, init="copy", max_rounds=None, scale=None, record=False,
                 confirm=1, err_dims=None):
    """Sliding-window Picard for any velocity function. Returns a PicardResult.

    f      f(x [n, H, A], ks [n] step indices) -> velocities [n, H, A]: one batched call.
           Step k is at time t_k = 1 + k * dt, dt = -1/d (1 -> 0, noise at t = 1).
    x0     starting noise [H, A]
    d      number of denoising steps
    W      window size (states per batched call), 1 <= W <= d
    tol    convergence tolerance on max|change| / scale (0 = only exact agreement)
    init   how states are guessed before any round has produced them:
             "copy"        x_k = last produced state (ParaDiGMS default)
             "extrapolate" x_k = last produced state + (k - filled) * dt * last velocity
             tensor [d+1, H, A]  a given trajectory, e.g. the previous action chunk's
    scale  normaliser for the error (default: std of the starting noise x_0)
    confirm   rounds in a row a state's change must stay <= tol before it is accepted
              (1 = accept as soon as two successive rounds agree; 2 = one extra confirming round)
    err_dims  action dims the change is measured on (e.g. slice(0, 7) = pi0's real dims;
              None = all). The other dims are still updated, only not checked.
    """
    if not 1 <= W <= d:
        raise ValueError(f"window W={W} must be in 1..d={d}")
    if confirm < 1:
        raise ValueError(f"confirm={confirm} must be >= 1")
    dims = slice(None) if err_dims is None else err_dims
    dt = -1.0 / d
    scale = float(x0.std()) if scale is None else float(scale)
    max_rounds = d if max_rounds is None else max_rounds

    xs = x0.unsqueeze(0).repeat(d + 1, 1, 1)
    if torch.is_tensor(init):
        if init.shape != xs.shape:
            raise ValueError(f"init trajectory has shape {tuple(init.shape)}, want {tuple(xs.shape)}")
        xs[1:] = init[1:]
    elif init not in ("copy", "extrapolate"):
        raise ValueError(f"unknown init {init!r}")

    res = PicardResult(xs=xs, rounds=0, nfe=0)
    s, filled, v_last = 0, 0, None     # x_0..x_filled have been produced by some round
    ok = torch.zeros(d + 1, dtype=torch.long)   # rounds in a row each state has stayed within tol
    while s < d:
        if res.rounds == max_rounds:
            res.converged = False
            break
        e = min(s + W, d)

        # 1. guess the stale states the window needs (inputs s..e-1, old value of x_e)
        if not torch.is_tensor(init) and e > filled:
            k = torch.arange(1, e - filled + 1, dtype=xs.dtype, device=xs.device).view(-1, 1, 1)
            if init == "extrapolate" and v_last is not None:
                xs[filled + 1:e + 1] = xs[filled] + k * dt * v_last
            else:
                xs[filled + 1:e + 1] = xs[filled]

        # 2-3. one batched call, then the prefix sum from the final state x_s
        v = f(xs[s:e], torch.arange(s, e))
        new = xs[s] + dt * torch.cumsum(v, dim=0)                    # x_{s+1} .. x_e

        # 4. per-step change (reduction), then accept the converged prefix
        err = (new - xs[s + 1:e + 1])[..., dims].abs().amax(dim=(1, 2)) / scale
        xs[s + 1:e + 1] = new
        res.rounds += 1
        res.nfe += e - s
        res.windows.append((s, e))
        res.errs.append(err)
        if record:
            res.snapshots.append(xs.clone())

        within = (err <= tol).cpu()
        ok[s + 1:e + 1] = torch.where(within, ok[s + 1:e + 1] + 1, torch.zeros_like(within, dtype=torch.long))
        bad = torch.nonzero(ok[s + 1:e + 1] < confirm)
        m = s + 1 + int(bad[0]) if bad.numel() else e + 1
        s = min(m, e)
        if e > filled:
            filled, v_last = e, v[-1]
    return res


def rel_err(got, want):
    """Phase 1 metric: max |got - want| / max |want|."""
    return float((got - want).abs().max() / want.abs().max())
