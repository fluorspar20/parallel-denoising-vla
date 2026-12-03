# Phase 5, A1: our reference expert vs LeRobot's pi0

_2026-12-01. Source read: `lerobot` 0.7.0 (PyPI), `policies/pi0/modeling_pi0.py`, `policies/pi_gemma.py`,
`policies/common/vla_utils.py`. The team's Euler venv installs LeRobot from git (reported as 0.7.1); the
code paths below were identical in the places that matter, but `reference/check_pi0_real.py` re-checks on
the real checkpoint with the Euler version._

## What pi0 runs per denoising step

`PI0Pytorch.denoise_step(state, prefix_pad_masks, past_key_values, x_t, timestep)`:

1. `embed_suffix`: suffix = **[state token, 50 action tokens]** (51 tokens).
   state token = `state_proj(state)`; action tokens = `action_time_mlp_out(silu(action_time_mlp_in([action_in_proj(x_t), time_emb])))`.
2. Masks: `make_att_2d_masks` with `att_masks = [1, 1, 0, ..., 0]` (cumulative-sum rule) gives
   - state token: sees the valid prefix and **itself only**;
   - action tokens: see the valid prefix, the **state token** and **all** action tokens (no causal mask).
3. Positions: `prefix_offsets + cumsum(suffix_pad) - 1`: state token at `n_valid`, actions at `n_valid + 1 .. n_valid + 50`
   (`n_valid` = number of non-padded prefix tokens).
4. The expert (Gemma, 18 layers) runs on the suffix only; each layer's keys/values are `[VLM prefix cache | suffix]`.
   The cache holds the VLM's **post-RoPE** keys for every prefix token, padded ones included (masked out).
5. Output: `action_out_proj(final_norm(x))[:, -50:]` (state token's output dropped), float32.

## Differences from `reference/model.py` and what we did

| Item | LeRobot pi0 | Our model before | Action taken |
|---|---|---|---|
| Robot-state token | present, 1 token, `state_proj` (32 -> D) | absent | Its K/V per layer do not depend on `x_t` or `t` (it never attends to actions), so compute them once per observation (`model.state_token_kv`) and append to the prefix. The expert and the CUDA kernels stay unchanged. |
| Prefix | real VLM K/V for image + language tokens, with a padding mask | random K/V, no mask | Export only the **valid** tokens (dropping masked keys leaves the softmax unchanged), so the attention kernels need no mask. |
| RoPE positions of the actions | `n_valid + 1 .. n_valid + 50` | `P .. P+H-1` | Identical if `prefix_len = n_valid + 1` (prefix incl. state token). `make_context` tables unchanged; `rope_tables(...)` factored out (bit-identical output, checked). |
| Weight layout | `nn.Linear` `[out, in]`, HF names | `[in, out]`, our names | `pi0_adapter.params_from_lerobot` (transposes, renames). |
| Time embedding | sin/cos, periods 4e-3 .. 4.0 geometric, float64, `[sin, cos]` | same | none (already equal) |
| Time MLP | `silu` once between `action_time_mlp_in` and `_out` | same | none |
| RMSNorm | `x * rsqrt(mean(x^2) + 1e-6) * (1 + w)` | same | none |
| Attention | 8 query heads, 1 K/V head, head dim 256, scale `HD^-0.5`, split-half RoPE, theta 10000 | same | none |
| MLP | GeGLU, tanh GELU | same | none |
| Input embedding scaling | none for the expert (embeddings passed in directly) | none | none |
| adaRMS | off for pi0 (on for pi0.5) | off | n/a; **pi0.5 would need adaRMS** |
| Output | `action_out_proj`, 32 dims, 7 real on LIBERO | same | error on the 7 real dims is reported separately (Phase 5, D2) |

Nothing else differs: the expert has no bias on q/k/v/o or the MLP; the biases are `action_in`, `time_mlp_*`,
`state_proj`, `action_out`.

## How the match is checked

| Check | Where | Result |
|---|---|---|
| State-token shortcut == explicit 51-token suffix with the real mask, for 1, 7, 20 prefix tokens | `test_pi0_match.py::test_state_token_trick` (no LeRobot needed) | pass, rel err < 1e-4 |
| Our `forward` == `denoise_step` at steps 0, 4, 9, and our sampler == `sample_actions`, on a random-weight `PI0Pytorch` with a padded prefix | `test_pi0_match.py::test_matches_lerobot` | velocity err **6.5e-6**, sampler err **6.0e-6** (tolerance 1e-4) |
| Negative controls: no state token (err 0.067), padding kept (0.68), RoPE off by one (0.32) | same test (state-token control is asserted) | the test can fail |
| Same comparison on the real checkpoint and real LIBERO frames | `reference/check_pi0_real.py`, `scripts/run_pi0_match.sh` | **PASS**: worst rel err **7.8e-6** (tol 1e-4) over 4 frames (0, 866, 1733, 2599), steps 0/4/9 and the sampler; real 7 action dims worst 2.2e-5. fp32 weights, lerobot 0.7.1, 174/174 expert weights equal the checkpoint; valid prefix 525-533 of 816 tokens. Euler, RTX 4000 SFF Ada (correctness only, not a timing node). The 4 offline pytest tests also passed there. |

Limits of the random-weight check: the VLM is gemma_300m (the vision projector is fixed at 2048 wide, so image
embeddings are faked, 256 tokens per camera); weights are random but scaled to O(1) activations. Everything
downstream of the embeddings (masks, cache layout, positions, expert math) is LeRobot's real code.
