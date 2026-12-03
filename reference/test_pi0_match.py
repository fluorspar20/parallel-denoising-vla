"""Phase 5, part A: does our reference expert equal the real pi0 expert?

1. test_state_token_trick  (fast, no LeRobot): the "state token K/V appended to the prefix" shortcut equals
   running the full 51-token suffix [state, 50 actions] with the explicit pi0 attention mask.
2. test_matches_lerobot    (slow, needs `pip install "lerobot[pi]"`; ~2 min and ~8 GB RAM on CPU): builds a
   random-weight PI0Pytorch (VLM and expert both gemma_300m, so no download is needed), and checks that
   our `forward` equals LeRobot's `denoise_step` and our sequential sampler equals `sample_actions`,
   with padded image/language tokens in the prefix. The real checkpoint is checked on Euler by
   scripts/run_pi0_match.sh (same code, real weights).

Run:  cd reference && python -m pytest -q test_pi0_match.py          (set PI0_MATCH=0 to skip the slow one)
"""

import math
import os
from dataclasses import replace

import pytest
import torch

from model import (Config, apply_rope, forward, gelu_tanh, init_params, make_context, rms_norm,
                   rope_tables, state_token_kv)
from sampler import sample_euler

torch.set_default_dtype(torch.float32)

# fp32 whole-model tolerance used throughout the project (CLAUDE.md): 1e-4, relative to the max value
TOL = 1e-4


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


# ---------------------------------------------------------------------------
# 1. The state-token shortcut vs the full suffix with explicit masks
# ---------------------------------------------------------------------------

def full_suffix_forward(p, cfg, prefix_k, prefix_v, state, x_t, temb):
    """pi0's expert the way LeRobot runs it: suffix = [state token, H action tokens] in one pass,
    with the 2D mask built from pi0's rules. Independent of model.layer / state_token_kv."""
    H, NH, HD = cfg.horizon, cfg.num_heads, cfg.head_dim
    n_valid = prefix_k.shape[1]
    T = H + 1
    # embeddings: [state | MLP(concat(action_in(x), temb))]
    a = x_t @ p["action_in.w"] + p["action_in.b"]
    h = torch.cat([a, temb.expand(H, -1)], dim=-1)
    h = torch.nn.functional.silu(h @ p["time_mlp_in.w"] + p["time_mlp_in.b"])
    acts = h @ p["time_mlp_out.w"] + p["time_mlp_out.b"]
    x = torch.cat([(state @ p["state_proj.w"] + p["state_proj.b"])[None], acts], dim=0)   # [T, D]
    # mask [T, n_valid + T]: prefix visible to all; state sees itself only; actions see state + all actions
    mask = torch.zeros(T, n_valid + T, dtype=torch.bool)
    mask[:, :n_valid] = True
    mask[0, n_valid] = True
    mask[1:, n_valid:] = True
    cos, sin = rope_tables(torch.arange(n_valid, n_valid + T), HD, cfg.rope_base)
    for l in range(cfg.depth):
        pre = f"layers.{l}."
        xn = rms_norm(x, p[pre + "attn_norm"], cfg.rms_eps)
        q = apply_rope((xn @ p[pre + "wq"]).view(T, NH, HD), cos, sin)
        k = apply_rope(xn @ p[pre + "wk"], cos, sin)
        v = xn @ p[pre + "wv"]
        K = torch.cat([prefix_k[l], k]); V = torch.cat([prefix_v[l], v])
        s = torch.einsum("tnd,sd->nts", q, K) / math.sqrt(HD)
        s = s.masked_fill(~mask[None], float("-inf"))
        o = torch.einsum("nts,sd->tnd", torch.softmax(s, -1), V).reshape(T, NH * HD)
        x = x + o @ p[pre + "wo"]
        xn = rms_norm(x, p[pre + "mlp_norm"], cfg.rms_eps)
        x = x + (gelu_tanh(xn @ p[pre + "w_gate"]) * (xn @ p[pre + "w_up"])) @ p[pre + "w_down"]
    x = rms_norm(x, p["final_norm"], cfg.rms_eps)
    return (x @ p["action_out.w"] + p["action_out.b"])[1:]          # drop the state token's output


@pytest.mark.parametrize("n_valid", [1, 7, 20])
def test_state_token_trick(n_valid):
    cfg = Config(horizon=6, action_dim=5, width=48, depth=3, mlp_dim=96, num_heads=3, head_dim=16,
                 prefix_len=n_valid + 1, num_steps=4)
    p = init_params(cfg, 0)
    g = torch.Generator().manual_seed(3)
    sd = 7
    p["state_proj.w"] = torch.randn(sd, cfg.width, generator=g) / math.sqrt(sd)
    p["state_proj.b"] = torch.randn(cfg.width, generator=g) * 0.02
    ctx = make_context(cfg, 1)
    pk = torch.randn(cfg.depth, n_valid, cfg.head_dim, generator=g)
    pv = torch.randn(cfg.depth, n_valid, cfg.head_dim, generator=g)
    state = torch.randn(sd, generator=g)
    x_t = torch.randn(cfg.horizon, cfg.action_dim, generator=g)
    for step in (0, cfg.num_steps - 1):
        temb = ctx["time_emb"][step]
        want = full_suffix_forward(p, cfg, pk, pv, state, x_t, temb)
        sk, sv = state_token_kv(p, cfg, pk, pv, state, n_valid)
        ctx2 = dict(ctx, prefix_k=torch.cat([pk, sk], 1), prefix_v=torch.cat([pv, sv], 1))
        got = forward(p, ctx2, cfg, x_t, temb)
        assert rel(got, want) < TOL, f"n_valid={n_valid} step={step}: rel err {rel(got, want):.2e}"


# ---------------------------------------------------------------------------
# 2. Against LeRobot's PI0Pytorch (random weights, same code path as the real checkpoint)
# ---------------------------------------------------------------------------

def _lerobot_available():
    if os.environ.get("PI0_MATCH") == "0":
        return False
    try:
        import lerobot.policies.pi0.modeling_pi0  # noqa: F401
        return True
    except Exception:
        return False


def randomize(model, seed=0):
    """Replace HF's near-zero default init with O(1) activations so masks and positions matter."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if prm.ndim >= 2:
                fan_in = prm[0].numel()
                prm.copy_(torch.randn(prm.shape, generator=g) / math.sqrt(fan_in))
            elif "norm" in name or "layernorm" in name:
                prm.copy_(torch.randn(prm.shape, generator=g) * 0.1)
            else:
                prm.copy_(torch.randn(prm.shape, generator=g) * 0.02)


@pytest.fixture(scope="module")
def lerobot_setup():
    if not _lerobot_available():
        pytest.skip("lerobot[pi] not installed (or PI0_MATCH=0)")
    from lerobot.policies.pi0.configuration_pi0 import PI0Config
    from lerobot.policies.pi0.modeling_pi0 import PI0Pytorch
    cfg = PI0Config(paligemma_variant="gemma_300m", action_expert_variant="gemma_300m",
                    dtype=torch.float32, device="cpu")
    torch.manual_seed(0)
    m = PI0Pytorch(cfg).eval()
    randomize(m)
    return m


def _observation(m, seed=1):
    """Two fake cameras (one masked out) and a language prompt with padding."""
    g = torch.Generator().manual_seed(seed)
    size = 224
    images = [torch.randn(1, 3, size, size, generator=g) for _ in range(2)]
    # The random-weight model pairs a 1024-wide VLM with the SigLIP projector's fixed 2048-wide output,
    # so the vision tower cannot run here: feed fake image embeddings (256 tokens per camera) instead.
    # Everything downstream (masks, cache, positions) is the real code path.
    fake = [torch.randn(1, 256, m.paligemma_with_expert.paligemma.model.language_model.config.hidden_size, generator=g) for _ in images]
    m._embed_images = lambda imgs: fake
    img_masks = [torch.tensor([True]), torch.tensor([False])]       # second camera absent
    lang = torch.randint(0, 1000, (1, 12), generator=g)
    lang_masks = torch.tensor([[True] * 9 + [False] * 3])           # 3 padding tokens
    state = torch.randn(1, m.config.max_state_dim, generator=g)
    noise = torch.randn(1, m.config.chunk_size, m.config.max_action_dim, generator=g)
    return images, img_masks, lang, lang_masks, state, noise


def test_matches_lerobot(lerobot_setup):
    import pi0_adapter as ad
    m = lerobot_setup
    images, img_masks, lang, lang_masks, state, noise = _observation(m)
    cfg = ad.expert_config(m)
    p = ad.params_from_lerobot(m)
    with torch.no_grad():
        cache, pad = ad.prefix_cache(m, images, img_masks, lang, lang_masks)
        ctx, cfg = ad.context_from_lerobot(m, p, cfg, cache, pad, state, noise)
        assert cfg.prefix_len == int(pad.sum()) + 1
        f_ref = ad.lerobot_denoise(m, cache, pad, state)

        # (a) one network call at several steps, from noise and from a perturbed x
        g = torch.Generator().manual_seed(5)
        for k in (0, 4, 9):
            for x in (noise, noise + 0.3 * torch.randn(noise.shape, generator=g)):
                t = ctx["times"][k].view(1)
                want = f_ref(x, t)[0]
                got = forward(p, ctx, cfg, x[0], ctx["time_emb"][k])
                assert rel(got, want) < TOL, f"step {k}: rel err {rel(got, want):.2e}"

        # negative control: without the state token the match must break (so the test can fail)
        n = int(pad.sum())
        no_state = dict(ctx, prefix_k=ctx["prefix_k"][:, :n], prefix_v=ctx["prefix_v"][:, :n])
        t = ctx["times"][0].view(1)
        worse = rel(forward(p, no_state, cfg, noise[0], ctx["time_emb"][0]), f_ref(noise, t)[0])
        assert worse > 100 * TOL, f"test is not sensitive to the state token (err {worse:.2e})"

        # (b) the whole sequential sampler (10 Euler steps) vs LeRobot's sample_actions
        want = m.sample_actions(images, img_masks, lang, lang_masks, state, noise=noise)[0]
        xs, _ = sample_euler(p, ctx, cfg)
        assert rel(xs[-1], want) < TOL, f"sampler: rel err {rel(xs[-1], want):.2e}"
