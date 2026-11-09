"""Small pi0-style action expert (ground truth, fp32).

Conventions (must match the CUDA code):
  * Linear weights are stored [in, out] row-major, so y = x @ W + b (GEMM with K=in, N=out).
  * Activations are row-major [rows, features]; rows = state token + H action tokens (S = H + 1).
  * Attention: n_heads query heads share ONE KV head (MQA). Keys = [prefix (P) ; suffix (S)], no mask.
  * RoPE (rotate-half) on suffix q/k only, suffix positions are P .. P+S-1. Prefix K/V are given (random).
  * RMSNorm: x * rsqrt(mean(x^2) + eps) * w
  * MLP: GeGLU  down( gelu_tanh(gate(x)) * up(x) )
"""
from dataclasses import dataclass, asdict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    hidden: int = 512
    layers: int = 6
    n_heads: int = 8
    head_dim: int = 64
    mlp: int = 2048
    horizon: int = 50      # H action tokens
    action_dim: int = 32
    state_dim: int = 32
    prefix_len: int = 256  # P
    steps: int = 10        # d
    eps: float = 1e-6
    rope_theta: float = 10000.0

    @property
    def seq(self):  # suffix tokens = state + actions
        return self.horizon + 1


def rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def sinusoidal(t, dim):
    """t: scalar or (B,) in [0,1]. Returns (B, dim) = [sin | cos] with periods 4e-3 .. 4."""
    t = t.reshape(-1).float()
    half = dim // 2
    freqs = 4e-3 * (4.0 / 4e-3) ** (torch.arange(half, dtype=torch.float32) / (half - 1))
    arg = 2 * math.pi * t[:, None] / freqs[None, :]
    return torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1)


def rope(x, pos, theta):
    """x: (B, S, nh, hd); pos: (S,). rotate-half."""
    hd = x.shape[-1]
    half = hd // 2
    inv = 1.0 / (theta ** (torch.arange(half, dtype=torch.float32) / half))
    ang = pos[:, None].float() * inv[None, :]  # (S, half)
    cos, sin = ang.cos()[None, :, None, :], ang.sin()[None, :, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Layer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        D, hd, nh = c.hidden, c.head_dim, c.n_heads
        self.c = c
        P = lambda *s: nn.Parameter(torch.randn(*s) * (1.0 / math.sqrt(s[0])))
        self.ln1 = nn.Parameter(torch.ones(D) + 0.1 * torch.randn(D))
        self.wq, self.wk, self.wv = P(D, nh * hd), P(D, hd), P(D, hd)
        self.wo = P(nh * hd, D)
        self.ln2 = nn.Parameter(torch.ones(D) + 0.1 * torch.randn(D))
        self.w_gate, self.w_up, self.w_down = P(D, c.mlp), P(D, c.mlp), P(c.mlp, D)

    def forward(self, h, k_pre, v_pre):
        """h: (B,S,D); k_pre,v_pre: (B,P,hd)."""
        c = self.c
        B, S, D = h.shape
        nh, hd = c.n_heads, c.head_dim
        x = rmsnorm(h, self.ln1, c.eps)
        q = (x @ self.wq).view(B, S, nh, hd)
        k = (x @ self.wk).view(B, S, 1, hd)
        v = x @ self.wv  # (B,S,hd)
        pos = torch.arange(S) + c.prefix_len
        q, k = rope(q, pos, c.rope_theta), rope(k, pos, c.rope_theta)
        K = torch.cat([k_pre, k[:, :, 0]], dim=1)  # (B,P+S,hd)
        V = torch.cat([v_pre, v], dim=1)
        att = torch.einsum("bsnd,bkd->bnsk", q, K) / math.sqrt(hd)
        att = att.softmax(-1)
        o = torch.einsum("bnsk,bkd->bsnd", att, V).reshape(B, S, nh * hd)
        h = h + o @ self.wo
        x = rmsnorm(h, self.ln2, c.eps)
        h = h + (F.gelu(x @ self.w_gate, approximate="tanh") * (x @ self.w_up)) @ self.w_down
        return h


class ActionExpert(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        D = c.hidden
        P = lambda *s: nn.Parameter(torch.randn(*s) * (1.0 / math.sqrt(s[0])))
        Z = lambda n: nn.Parameter(0.02 * torch.randn(n))
        self.w_state, self.b_state = P(c.state_dim, D), Z(D)
        self.w_act, self.b_act = P(c.action_dim, D), Z(D)
        self.w_t1, self.b_t1 = P(2 * D, D), Z(D)   # [action_emb | time_emb] -> D
        self.w_t2, self.b_t2 = P(D, D), Z(D)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.ln_f = nn.Parameter(torch.ones(D))
        self.w_out, self.b_out = P(D, c.action_dim), Z(c.action_dim)

    @torch.no_grad()
    def velocity(self, x_t, t, state, k_pre, v_pre, return_acts=False):
        """x_t (B,H,A); t scalar; state (B,state_dim); k_pre,v_pre: lists (per layer) of (B,P,hd). -> (B,H,A)"""
        c = self.c
        B = x_t.shape[0]
        a = x_t @ self.w_act + self.b_act
        te = sinusoidal(torch.as_tensor(t), c.hidden).expand(B, -1)[:, None, :].expand(-1, c.horizon, -1)
        a = F.silu(torch.cat([a, te], -1) @ self.w_t1 + self.b_t1) @ self.w_t2 + self.b_t2
        s = (state @ self.w_state + self.b_state)[:, None, :]
        h = torch.cat([s, a], 1)  # (B,S,D)
        acts = {"embed": h.clone()}
        for i, L in enumerate(self.layers):
            h = L(h, k_pre[i], v_pre[i])
            acts[f"layer{i}"] = h.clone()
        h = rmsnorm(h, self.ln_f, c.eps)
        v = h[:, 1:] @ self.w_out + self.b_out
        return (v, acts) if return_acts else v


def make_inputs(c: Config, seed=0, batch=1):
    g = torch.Generator().manual_seed(seed + 1)
    state = torch.randn(batch, c.state_dim, generator=g)
    noise = torch.randn(batch, c.horizon, c.action_dim, generator=g)
    k_pre = [torch.randn(batch, c.prefix_len, c.head_dim, generator=g) for _ in range(c.layers)]
    v_pre = [torch.randn(batch, c.prefix_len, c.head_dim, generator=g) for _ in range(c.layers)]
    return state, noise, k_pre, v_pre


def build_model(c: Config, seed=0):
    torch.manual_seed(seed)
    return ActionExpert(c).eval()
