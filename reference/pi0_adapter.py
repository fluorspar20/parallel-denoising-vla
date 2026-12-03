"""Bridge between LeRobot's pi0 (PI0Pytorch) and our reference model (model.py).

  params_from_lerobot(m)        weights of the action expert in our naming and [in, out] layout
  context_from_lerobot(m, ...)  everything the expert needs for one observation: the VLM's prefix
                                K/V (valid tokens only, plus the state token), noise, time and RoPE tables
  lerobot_denoise(m, ...)       LeRobot's own velocity function for the same observation (the reference)

Why the context looks the way it does (checked against lerobot 0.7.0, modeling_pi0.py):
  * LeRobot's expert sees [prefix cache | state token | 50 action tokens]. The state token attends to
    the prefix and itself only; action tokens attend to the prefix, the state token and all action
    tokens. So the state token's K/V do not depend on x_t or t and are computed once here
    (model.state_token_kv) and appended to the prefix: our expert then only runs the 50 action tokens.
  * Padded prefix tokens are masked out in LeRobot. Dropping them gives the same softmax, so the
    attention kernels need no mask.
  * Action tokens sit at RoPE positions n_valid + 1 .. n_valid + 50 (state token at n_valid), which
    is model.make_context's "P .. P+H-1" with P = n_valid + 1 = the length of our prefix.
  * The prefix cache holds already-roped keys (post-RoPE), as our attention expects.

The hard part of the match (masks, positions, cache layout) is what reference/test_pi0_match.py checks.
"""

import torch

from model import Config, rope_tables, state_token_kv


def expert_config(lerobot_model, num_steps=None) -> Config:
    """Our Config for the action expert inside a PI0Pytorch (prefix_len is set per observation)."""
    c = lerobot_model.config
    g = lerobot_model.paligemma_with_expert.gemma_expert.model.config
    return Config(horizon=c.chunk_size, action_dim=c.max_action_dim, width=g.hidden_size,
                  depth=g.num_hidden_layers, mlp_dim=g.intermediate_size,
                  num_heads=g.num_attention_heads, head_dim=g.head_dim, prefix_len=0,
                  num_steps=num_steps or c.num_inference_steps, rope_base=float(g.rope_parameters["rope_theta"])
                  if getattr(g, "rope_parameters", None) else 10000.0, rms_eps=g.rms_norm_eps)


def params_from_lerobot(m) -> dict:
    """Expert weights in our naming, float32, linear weights transposed to [in, out]."""
    sd = {k: v.detach().to(torch.float32).cpu() for k, v in m.state_dict().items()}
    ex = "paligemma_with_expert.gemma_expert.model."
    T = lambda k: sd[k].t().contiguous()
    p = {
        "action_in.w": T("action_in_proj.weight"), "action_in.b": sd["action_in_proj.bias"],
        "time_mlp_in.w": T("action_time_mlp_in.weight"), "time_mlp_in.b": sd["action_time_mlp_in.bias"],
        "time_mlp_out.w": T("action_time_mlp_out.weight"), "time_mlp_out.b": sd["action_time_mlp_out.bias"],
        "state_proj.w": T("state_proj.weight"), "state_proj.b": sd["state_proj.bias"],
        "final_norm": sd[ex + "norm.weight"],
        "action_out.w": T("action_out_proj.weight"), "action_out.b": sd["action_out_proj.bias"],
    }
    L = sum(1 for k in sd if k.startswith(ex + "layers.") and k.endswith("input_layernorm.weight"))
    for l in range(L):
        a = f"{ex}layers.{l}."
        pre = f"layers.{l}."
        p[pre + "attn_norm"] = sd[a + "input_layernorm.weight"]
        p[pre + "wq"] = T(a + "self_attn.q_proj.weight")
        p[pre + "wk"] = T(a + "self_attn.k_proj.weight")
        p[pre + "wv"] = T(a + "self_attn.v_proj.weight")
        p[pre + "wo"] = T(a + "self_attn.o_proj.weight")
        p[pre + "mlp_norm"] = sd[a + "post_attention_layernorm.weight"]
        p[pre + "w_gate"] = T(a + "mlp.gate_proj.weight")
        p[pre + "w_up"] = T(a + "mlp.up_proj.weight")
        p[pre + "w_down"] = T(a + "mlp.down_proj.weight")
    return p


@torch.no_grad()
def prefix_cache(m, images, img_masks, lang_tokens, lang_masks):
    """Run the VLM on the prefix like PI0Pytorch.sample_actions does.

    Returns (past_key_values, prefix_pad_masks [1, S]); the cache holds post-RoPE keys.
    """
    from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d

    embs, pad, att = m.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    att2d = make_att_2d_masks(pad, att)
    pos = torch.cumsum(pad, dim=1) - 1
    m.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, cache = m.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(att2d), position_ids=pos, past_key_values=None,
        inputs_embeds=[embs, None], use_cache=True)
    return cache, pad


def _layer_kv(cache, l):
    lay = cache.layers[l] if hasattr(cache, "layers") else None
    if lay is not None:
        return lay.keys, lay.values
    return cache.key_cache[l], cache.value_cache[l]      # older transformers


@torch.no_grad()
def context_from_lerobot(m, p, cfg, cache, pad, state, noise) -> tuple:
    """Our context dict for one observation, and the config with prefix_len set.

    cache, pad: from prefix_cache. state: [1, max_state_dim]. noise: [1, H, A].
    Returns (ctx, cfg_with_prefix_len).
    """
    valid = pad[0].bool()
    n_valid = int(valid.sum())
    ks, vs = [], []
    for l in range(cfg.depth):
        k, v = _layer_kv(cache, l)                       # [1, 1, S, HD]
        ks.append(k[0, 0][valid].float().cpu())
        vs.append(v[0, 0][valid].float().cpu())
    pk, pv = torch.stack(ks), torch.stack(vs)           # [L, n_valid, HD]
    sk, sv = state_token_kv(p, cfg, pk, pv, state[0].float().cpu(), n_valid)
    pk, pv = torch.cat([pk, sk], dim=1), torch.cat([pv, sv], dim=1)   # [L, n_valid + 1, HD]

    cfg = Config(**{**cfg.to_dict(), "prefix_len": n_valid + 1})
    # Same tables as model.make_context: t_k = 1 - k/d; periods 4e-3 .. 4.0; RoPE at P .. P+H-1.
    f64 = torch.float64
    d, D, H = cfg.num_steps, cfg.width, cfg.horizon
    times = 1.0 - torch.arange(d, dtype=f64) / d
    frac = torch.linspace(0.0, 1.0, D // 2, dtype=f64)
    period = m.config.min_period * (m.config.max_period / m.config.min_period) ** frac
    ang = times[:, None] * (2.0 * torch.pi / period)[None, :]
    cos, sin = rope_tables(torch.arange(n_valid + 1, n_valid + 1 + H), cfg.head_dim, cfg.rope_base)
    ctx = {"noise": noise[0].float().cpu(), "prefix_k": pk, "prefix_v": pv, "times": times.float(),
           "time_emb": torch.cat([ang.sin(), ang.cos()], dim=-1).float(), "rope_cos": cos, "rope_sin": sin}
    return ctx, cfg


@torch.no_grad()
def lerobot_denoise(m, cache, pad, state):
    """LeRobot's velocity function for this observation: f(x [1,H,A], t [1]) -> [1,H,A]."""
    return lambda x, t: m.denoise_step(state=state, prefix_pad_masks=pad, past_key_values=cache,
                                       x_t=x, timestep=t)
