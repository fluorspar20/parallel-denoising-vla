"""Correctness tests for the Picard reference (run: cd reference && python -m pytest -q).

What must hold for any model, any weights:
  - the batched velocity call equals separate calls (the Picard primitive)
  - W = 1 is the sequential sampler: R = d, same trajectory
  - tol = 0: Picard reproduces the sequential trajectory to fp tolerance, with R <= d
  - the window start advances by >= 1 every round
  - with a loose tolerance Picard needs fewer rounds, and the answer stays close
"""

import dataclasses

import pytest
import torch

from model import PRESETS, init_params, make_context
from picard import picard, picard_solve, rel_err, velocities
from sampler import sample_euler

torch.set_grad_enabled(False)

FP32_TOL = 1e-5     # fp32 rounding: cumsum adds in a different order than step-by-step


def setup(preset="tiny", d=None, wseed=0, iseed=1):
    cfg = PRESETS[preset]
    if d is not None:
        cfg = dataclasses.replace(cfg, num_steps=d)
    return cfg, init_params(cfg, wseed), make_context(cfg, iseed)


@pytest.mark.parametrize("preset", ["tiny", "small"])
def test_batched_velocities_match_loop(preset):
    cfg, p, ctx = setup(preset)
    x = torch.randn(4, cfg.horizon, cfg.action_dim, generator=torch.Generator().manual_seed(5))
    ks = torch.tensor([0, 3, 1, 2])
    got = velocities(p, ctx, cfg, x, ks, batched=True)
    want = velocities(p, ctx, cfg, x, ks, batched=False)
    assert rel_err(got, want) < FP32_TOL


@pytest.mark.parametrize("d", [4, 10])
def test_window_one_is_sequential(d):
    cfg, p, ctx = setup(d=d)
    xs_seq, _ = sample_euler(p, ctx, cfg)
    r = picard(p, ctx, cfg, W=1, tol=1e-3)
    assert r.rounds == d and r.nfe == d
    assert torch.allclose(r.xs, xs_seq, rtol=0, atol=1e-6)


@pytest.mark.parametrize("init", ["copy", "extrapolate"])
@pytest.mark.parametrize("W", [2, 3, 5, 10])
def test_tol_zero_reproduces_sequential(W, init):
    cfg, p, ctx = setup(d=10)
    xs_seq, _ = sample_euler(p, ctx, cfg)
    r = picard(p, ctx, cfg, W=W, tol=0.0, init=init)
    assert r.converged and r.rounds <= cfg.num_steps
    assert rel_err(r.xs, xs_seq) < FP32_TOL


def test_exactly_d_rounds_reproduces_sequential_small():
    # The plan's hard correctness test, on the Phase 1 preset with a full window.
    cfg, p, ctx = setup("small")
    xs_seq, _ = sample_euler(p, ctx, cfg)
    r = picard(p, ctx, cfg, W=cfg.num_steps, tol=0.0)
    assert r.rounds <= cfg.num_steps
    assert rel_err(r.xs[-1], xs_seq[-1]) < FP32_TOL


@pytest.mark.parametrize("W", [1, 3, 10])
def test_window_start_always_advances(W):
    cfg, p, ctx = setup(d=10)
    r = picard(p, ctx, cfg, W=W, tol=1e-4)
    starts = [s for s, _ in r.windows]
    assert all(b > a for a, b in zip(starts, starts[1:]))
    assert all(e - s <= W for s, e in r.windows)
    assert r.nfe == sum(e - s for s, e in r.windows)


def test_loose_tolerance_needs_fewer_rounds():
    cfg, p, ctx = setup("small")
    xs_seq, _ = sample_euler(p, ctx, cfg)
    tight = picard(p, ctx, cfg, W=10, tol=0.0)
    loose = picard(p, ctx, cfg, W=10, tol=1e-1)
    assert loose.rounds <= tight.rounds
    assert rel_err(loose.xs[-1], xs_seq[-1]) < 0.5   # loose but not garbage


def test_given_trajectory_init_at_solution_converges_in_one_pass():
    # Starting from the exact sequential trajectory, every change is ~0, so a full
    # window is accepted after one round.
    cfg, p, ctx = setup(d=10)
    xs_seq, _ = sample_euler(p, ctx, cfg)
    r = picard(p, ctx, cfg, W=10, tol=1e-5, init=xs_seq.clone())
    assert r.rounds == 1
    assert rel_err(r.xs, xs_seq) < FP32_TOL


def test_max_rounds_stops_early():
    cfg, p, ctx = setup(d=10)
    r = picard(p, ctx, cfg, W=2, tol=0.0, max_rounds=3)
    assert not r.converged and r.rounds == 3


def test_bad_arguments():
    cfg, p, ctx = setup(d=4)
    with pytest.raises(ValueError):
        picard(p, ctx, cfg, W=5, tol=1e-3)
    with pytest.raises(ValueError):
        picard(p, ctx, cfg, W=2, tol=1e-3, init="nope")


# ---- stricter convergence tests: confirm, err_dims ----

@pytest.mark.parametrize("W", [3, 10])
def test_confirm_two_is_stricter_and_still_exact_at_tol_zero(W):
    cfg, p, ctx = setup(d=10)
    xs_seq, _ = sample_euler(p, ctx, cfg)
    for tol in (1e-1, 1e-2):
        r1 = picard(p, ctx, cfg, W=W, tol=tol, confirm=1)
        r2 = picard(p, ctx, cfg, W=W, tol=tol, confirm=2)
        assert r1.rounds <= r2.rounds <= cfg.num_steps
        starts = [s for s, _ in r2.windows]
        assert all(b > a for a, b in zip(starts, starts[1:]))
    r0 = picard(p, ctx, cfg, W=W, tol=0.0, confirm=2)
    assert rel_err(r0.xs, xs_seq) < FP32_TOL


def test_err_dims_only_checks_the_chosen_dims():
    # Velocity is zero on dims 0..3 and depends on x on dims 4..: measuring only dims 0..3
    # sees no change at all, so a full window is accepted after one round.
    g = torch.Generator().manual_seed(0)
    M = torch.randn(8, 8, generator=g)

    def f(x, ks):
        v = torch.tanh(x @ M)
        v[..., :4] = 0
        return v
    x0 = torch.randn(5, 8, generator=g)
    only_static = picard_solve(f, x0, 10, 10, 1e-3, err_dims=slice(0, 4))
    all_dims = picard_solve(f, x0, 10, 10, 1e-3)
    assert only_static.rounds == 1
    assert all_dims.rounds > 1


def test_confirm_must_be_positive():
    cfg, p, ctx = setup(d=4)
    with pytest.raises(ValueError):
        picard(p, ctx, cfg, W=2, tol=1e-3, confirm=0)
