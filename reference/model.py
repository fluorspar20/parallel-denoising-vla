"""pi0-style action expert in plain PyTorch: the ground truth for the CUDA code.

Written as plain functions over a dict of tensors (not nn.Module) so that every
operation maps one-to-one onto a CUDA kernel we will write later.

Shape letters used in comments:
  H   action horizon = number of action tokens in the chunk (pi0: 50)
  A   action dimension (pi0: 32, padded)
  D   model width
  F   MLP hidden width
  NH  number of query heads,  HD  head dim   (multi-query attention: 1 K/V head)
  P   prefix length = image+language tokens produced by the VLM (random here)
  L   number of layers
  d   number of denoising steps (pi0: 10)

Weight convention: every linear weight is stored [in, out] so that y = x @ W.
(nn.Linear stores [out, in]; we avoid it so the CUDA GEMM sees the same layout.)

Simplifications vs. real pi0 (fine for a performance study):
  - no robot-state token; the suffix is just the H action tokens
  - the prefix K/V cache is random, standing in for the VLM's per-layer cache
"""

import math
from dataclasses import dataclass, asdict, replace

import torch
import torch.nn.functional as Fn


@dataclass(frozen=True)
class Config:
    horizon: int = 50        # H
    action_dim: int = 32     # A
    width: int = 512         # D
    depth: int = 8           # L
    mlp_dim: int = 2048      # F
    num_heads: int = 8       # NH
    head_dim: int = 64       # HD
    prefix_len: int = 128    # P
    num_steps: int = 10      # d
    rope_base: float = 10000.0
    rms_eps: float = 1e-6

    @property
    def q_dim(self) -> int:
        return self.num_heads * self.head_dim

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    # For debugging kernels: small enough to print and eyeball.
    "tiny": Config(horizon=8, action_dim=4, width=32, depth=2, mlp_dim=64,
                   num_heads=2, head_dim=16, prefix_len=8, num_steps=4),
    # Phase 1 default: ~30M params = ~118 MB fp32, larger than the ~48 MB L2,
    # so weights really stream from DRAM every step (the memory-bound regime).
    "small": Config(),
    # Phase 5: matches pi0's Gemma-300M action expert (~310M params, ~1.2 GB fp32).
    "pi0": Config(width=1024, depth=18, mlp_dim=4096, num_heads=8, head_dim=256,
                  prefix_len=816),
}


# --------------------------------------------------------------------------
# Parameters and inputs
# --------------------------------------------------------------------------

def init_params(cfg: Config, seed: int = 0) -> dict:
    """Random weights. Scaled by 1/sqrt(fan_in) so activations stay O(1)."""
    g = torch.Generator().manual_seed(seed)

    def lin(k, n):   # [in, out]
        return torch.randn(k, n, generator=g) / math.sqrt(k)

    def bias(n):
        return torch.randn(n, generator=g) * 0.02

    def norm(n):     # Gemma stores (scale - 1); nonzero so tests actually exercise it
        return torch.randn(n, generator=g) * 0.1

    D, F, A, HD, QD = cfg.width, cfg.mlp_dim, cfg.action_dim, cfg.head_dim, cfg.q_dim
    p = {
        "action_in.w": lin(A, D), "action_in.b": bias(D),
        "time_mlp_in.w": lin(2 * D, D), "time_mlp_in.b": bias(D),
        "time_mlp_out.w": lin(D, D), "time_mlp_out.b": bias(D),
    }
    for l in range(cfg.depth):
        pre = f"layers.{l}."
        p[pre + "attn_norm"] = norm(D)
        p[pre + "wq"] = lin(D, QD)
        p[pre + "wk"] = lin(D, HD)   # one K head and one V head (multi-query)
        p[pre + "wv"] = lin(D, HD)
        p[pre + "wo"] = lin(QD, D)
        p[pre + "mlp_norm"] = norm(D)
        p[pre + "w_gate"] = lin(D, F)
        p[pre + "w_up"] = lin(D, F)
        p[pre + "w_down"] = lin(F, D)
    p["final_norm"] = norm(D)
    p["action_out.w"] = lin(D, A)
    p["action_out.b"] = bias(A)
    return p


def rope_tables(positions, head_dim, base):
    """cos/sin tables [len(positions), head_dim/2] for the given integer positions.

    Angle for position p and frequency i is p * base^(-i / (HD/2)), computed in float64 and
    rounded to float32 once, so CUDA and PyTorch use bit-identical values.
    """
    pos = torch.as_tensor(positions).to(torch.float64)
    inv_freq = base ** (-torch.arange(head_dim // 2, dtype=torch.float64) / (head_dim // 2))
    ang = pos[:, None] * inv_freq[None, :]
    return ang.cos().float(), ang.sin().float()


def make_context(cfg: Config, seed: int = 1) -> dict:
    """Everything the action expert needs besides weights and x_t.

    Random inputs: noise (starting point x_0 at t=1) and the per-layer prefix K/V.
    Precomputed tables (computed in float64, then rounded to float32 once):
      times     [d]           t_k = 1 - k/d
      time_emb  [d, D]        sinusoidal embedding of each t_k
      rope_cos/rope_sin [H, HD/2]  rotary tables for suffix positions P..P+H-1
    We export the tables instead of recomputing them in CUDA so that both sides
    use bit-identical values (sin/cos of large angles differ between libraries).
    They do not depend on x, so they are off the critical path anyway.
    """
    g = torch.Generator().manual_seed(seed)
    L, P, H, HD, D, d = (cfg.depth, cfg.prefix_len, cfg.horizon, cfg.head_dim,
                         cfg.width, cfg.num_steps)
    f64 = torch.float64

    times = 1.0 - torch.arange(d, dtype=f64) / d

    # pi0 time embedding: periods spaced geometrically from 4e-3 to 4.0
    frac = torch.linspace(0.0, 1.0, D // 2, dtype=f64)
    period = 4e-3 * (4.0 / 4e-3) ** frac
    ang = times[:, None] * (2.0 * math.pi / period)[None, :]
    time_emb = torch.cat([ang.sin(), ang.cos()], dim=-1)

    # RoPE for the H action tokens at positions P .. P+H-1
    # (real pi0: P = valid prefix tokens + 1, because the state token sits at position P-1)
    rope_cos, rope_sin = rope_tables(torch.arange(P, P + H), HD, cfg.rope_base)

    return {
        "noise": torch.randn(H, cfg.action_dim, generator=g),
        "prefix_k": torch.randn(L, P, HD, generator=g),   # treated as already-roped
        "prefix_v": torch.randn(L, P, HD, generator=g),
        "times": times.float(),
        "time_emb": time_emb.float(),
        "rope_cos": rope_cos,
        "rope_sin": rope_sin,
    }


# --------------------------------------------------------------------------
# Building blocks (each becomes one CUDA kernel, or part of one)
# --------------------------------------------------------------------------

def rms_norm(x, w, eps):
    """Gemma RMSNorm: x / sqrt(mean(x^2) + eps) * (1 + w). Row-wise over last dim."""
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * (1.0 + w)


def apply_rope(x, cos, sin):
    """Rotary embedding, "split-half" form. x: [H, ..., HD], cos/sin: [H, HD/2].

    Pairs element i with element i + HD/2 and rotates the 2-vector by the angle
    for (position, frequency i). Encodes token position into q and k.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    while cos.dim() < x.dim():           # broadcast over the head axis for q
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def gelu_tanh(x):
    return Fn.gelu(x, approximate="tanh")


def _noop(name, val):
    pass


def layer(p, ctx, cfg, l, x, rec=_noop):
    """One pre-norm transformer block: x += Attn(norm(x)); x += MLP(norm(x))."""
    pre = f"layers.{l}."
    H, NH, HD = cfg.horizon, cfg.num_heads, cfg.head_dim

    # ---- attention ----
    xn = rms_norm(x, p[pre + "attn_norm"], cfg.rms_eps);           rec("attn_norm", xn)
    q = xn @ p[pre + "wq"]                                          # [H, NH*HD]
    k = xn @ p[pre + "wk"]                                          # [H, HD]
    v = xn @ p[pre + "wv"]                                          # [H, HD]
    rec("q", q); rec("k", k); rec("v", v)

    q = apply_rope(q.view(H, NH, HD), ctx["rope_cos"], ctx["rope_sin"])
    k = apply_rope(k, ctx["rope_cos"], ctx["rope_sin"])
    rec("q_rope", q.reshape(H, NH * HD)); rec("k_rope", k)

    # Action tokens attend to the whole prefix and to all action tokens (no mask).
    K = torch.cat([ctx["prefix_k"][l], k], dim=0)                   # [P+H, HD]
    V = torch.cat([ctx["prefix_v"][l], v], dim=0)                   # [P+H, HD]
    scores = torch.einsum("hnd,sd->nhs", q, K) / math.sqrt(HD)      # [NH, H, P+H]
    probs = torch.softmax(scores, dim=-1)
    o = torch.einsum("nhs,sd->hnd", probs, V).reshape(H, NH * HD)   # [H, NH*HD]
    rec("attn_out", o)

    x = x + o @ p[pre + "wo"];                                      rec("attn_resid", x)

    # ---- MLP (GeGLU) ----
    xn = rms_norm(x, p[pre + "mlp_norm"], cfg.rms_eps);             rec("mlp_norm", xn)
    hgate = gelu_tanh(xn @ p[pre + "w_gate"]) * (xn @ p[pre + "w_up"])  # [H, F]
    rec("mlp_act", hgate)
    x = x + hgate @ p[pre + "w_down"]
    return x


def state_token_kv(p, cfg, prefix_k, prefix_v, state, position):
    """Per-layer K/V of pi0's robot-state token, to be appended to the prefix cache.

    Real pi0 puts one state token in front of the H action tokens. It attends to the valid
    prefix and to itself only (never to the action tokens), so its hidden state, and therefore
    its K/V at every layer, do not depend on x_t or t: compute once per observation.
    The action tokens then attend to [prefix | state token | action tokens], which is exactly
    what the model already does with a prefix of one more token.

    prefix_k / prefix_v: [L, n_valid, HD] (valid tokens only, already roped); state: [state_dim]
    (padded to pi0's max_state_dim); position: its RoPE position (= n_valid).
    Returns (k, v), each [L, 1, HD]; k is roped. Needs p["state_proj.w"] [state_dim, D] and
    p["state_proj.b"].
    """
    cfg1 = replace(cfg, horizon=1)
    cos, sin = rope_tables([position], cfg.head_dim, cfg.rope_base)
    ctx = {"rope_cos": cos, "rope_sin": sin, "prefix_k": prefix_k, "prefix_v": prefix_v}
    x = (state @ p["state_proj.w"] + p["state_proj.b"]).view(1, -1)      # [1, D]
    ks, vs = [], []
    for l in range(cfg.depth):
        got = {}
        x = layer(p, ctx, cfg1, l, x, lambda name, val, got=got: got.__setitem__(name, val))
        ks.append(got["k_rope"])
        vs.append(got["v"])
    return torch.stack(ks), torch.stack(vs)


def forward(p, ctx, cfg, x_t, temb, trace=None):
    """One network call: velocity v = f(x_t, t). x_t: [H, A], temb: [D] -> [H, A].

    If `trace` is a dict, intermediate activations are stored in it
    (every sub-op of layer 0, plus the output of every layer).
    """
    def rec_top(name, val):
        if trace is not None:
            trace[name] = val.detach().clone()

    H = cfg.horizon
    # Embed noisy actions and mix in the time: MLP(concat(action_in(x), temb))
    a = x_t @ p["action_in.w"] + p["action_in.b"]                   # [H, D]
    h = torch.cat([a, temb.expand(H, -1)], dim=-1)                   # [H, 2D]
    h = Fn.silu(h @ p["time_mlp_in.w"] + p["time_mlp_in.b"])
    x = h @ p["time_mlp_out.w"] + p["time_mlp_out.b"]                # [H, D]
    rec_top("embed", x)

    for l in range(cfg.depth):
        if trace is not None and l == 0:
            rec = lambda name, val: rec_top(f"layer0.{name}", val)
        else:
            rec = _noop
        x = layer(p, ctx, cfg, l, x, rec)
        rec_top(f"layer{l}.out", x)

    x = rms_norm(x, p["final_norm"], cfg.rms_eps)
    v = x @ p["action_out.w"] + p["action_out.b"]                    # [H, A]
    rec_top("velocity", v)
    return v
