"""Tests for the warm-start initial guesses (run: cd reference && python -m pytest -q)."""

import dataclasses

import torch

from model import PRESETS, init_params, make_context
from picard import picard, rel_err
from sampler import sample_euler
from warmstart import INITS, run_case, warm_inits

torch.set_grad_enabled(False)


def _traj(d=10, H=8, A=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(d + 1, H, A, generator=g), d


def test_interp_endpoints_and_shift():
    xs_prev, d = _traj()
    x0 = xs_prev[0]
    inits = warm_inits(xs_prev, x0, d, gap=3)
    a_prev = xs_prev[-1]
    for name in ("prev_interp", "prev_interp_shift"):
        assert torch.allclose(inits[name][0], x0)                 # t = 1: the noise
    assert torch.allclose(inits["prev_interp"][-1], a_prev)       # t = 0: the previous action chunk
    shifted = inits["prev_interp_shift"][-1]
    assert torch.allclose(shifted[:-3], a_prev[3:])               # actions already executed dropped
    assert torch.allclose(shifted[-3:], a_prev[-1:].expand(3, -1))  # tail padded with the last action
    assert torch.equal(inits["prev_traj"], xs_prev)
    assert inits["prev_traj"].data_ptr() != xs_prev.data_ptr()   # a copy, not a view


def test_gap_longer_than_chunk_is_last_action():
    xs_prev, d = _traj(H=8)
    shifted = warm_inits(xs_prev, xs_prev[0], d, gap=50)["prev_interp_shift"][-1]
    assert torch.allclose(shifted, xs_prev[-1, -1:].expand(8, -1))


def test_same_observation_warm_start_is_one_round():
    # Previous call == this call: the previous trajectory is the answer, so a full window
    # is accepted after one round and matches sequential.
    cfg = dataclasses.replace(PRESETS["tiny"], num_steps=10)
    p, ctx = init_params(cfg, 0), make_context(cfg, 1)
    xs_seq, _ = sample_euler(p, ctx, cfg)
    init = warm_inits(xs_seq, ctx["noise"], cfg.num_steps, gap=1)["prev_traj"]
    r = picard(p, ctx, cfg, W=10, tol=1e-4, init=init)
    assert r.rounds == 1
    assert rel_err(r.xs, xs_seq) < 1e-5


def test_run_case_covers_all_inits_and_converges():
    cfg = dataclasses.replace(PRESETS["tiny"], num_steps=6)
    p, ctx = init_params(cfg, 0), make_context(cfg, 1)
    from picard import picard_solve, velocities

    def f(x, ks):
        return velocities(p, ctx, cfg, x, ks)
    x0 = ctx["noise"]
    seq = picard_solve(f, x0, 6, 1, 0.0)
    rows = run_case(f, x0, 6, seq, warm_inits(seq.xs, x0, 6, 2), Ws=[2, 6], tols=[0.0], a_real=cfg.action_dim)
    assert {r["init"] for r in rows} == set(INITS)
    assert len(rows) == len(INITS) * 2
    for r in rows:
        assert r["R"] <= 6 and r["action_err"] < 1e-5   # tol = 0 always reproduces sequential
