"""Phase 2 on trained weights: Picard rounds R for LeRobot's pi0 on recorded robot observations.

How it hooks in: LeRobot's pi0 runs its denoising loop through
`lerobot.policies.pi0.modeling_pi0.euler_integrate(denoise_fn, noise, num_steps, ...)`, where
`denoise_fn(x_t [B, 50, 32], t [B]) -> v_t` is one action-expert call against the prefix KV
cache of the current observation. We wrap that function: LeRobot's own sequential loop still
runs (it is the reference answer), and we keep `denoise_fn`, so our Picard sampler
(picard.picard_solve) can call the trained velocity field on the same observation and noise.

Self-check: our own W = 1 run must reproduce LeRobot's sequential output; if it does not,
the hook or the time convention is wrong and the script stops.

On Euler everything runs as Slurm jobs (no direct execution on the login node):
    sbatch scripts/setup_pi0_env.sh     # venv + downloads (calls this script with --prefetch)
    sbatch scripts/run_pi0_study.sh     # the study (offline), results/phase2/pi0_libero/
Summarising an existing runs.csv needs no GPU or lerobot:
    python reference/trained_pi0.py --summarise --out results/phase2/pi0_libero
"""

import argparse
import csv
import os
import sys
import time

import torch

from picard import picard_solve
from study_convergence import predicted_speedup

MODEL = "lerobot/pi0_libero_base"
DATASET = "lerobot/libero"
TOKENIZER = "google/paligemma-3b-pt-224"     # gated: accept the Gemma license on the Hub first
DEFAULT_EPISODES = list(range(0, 1600, 100))  # spread over the dataset's 40 tasks


def rel(got, want):
    return float((got - want).abs().max() / want.abs().max())


def prefetch(args):
    """Download model, tokenizer and the selected episodes (run on a node with internet)."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    print("model     ->", snapshot_download(args.model))
    AutoTokenizer.from_pretrained(TOKENIZER)
    print("tokenizer -> ok")
    ds = LeRobotDataset(args.dataset, episodes=args.episodes)
    print(f"dataset   -> {len(ds)} frames from {len(args.episodes)} episodes")


class Hook:
    """Wraps modeling_pi0.euler_integrate and keeps the last call's velocity function."""

    def __init__(self):
        import lerobot.policies.pi0.modeling_pi0 as m
        if not hasattr(m, "euler_integrate"):
            raise SystemExit("this lerobot version has no modeling_pi0.euler_integrate; "
                             "the hook needs updating (see the module docstring)")
        self.m, self.orig, self.fn, self.out = m, m.euler_integrate, None, None
        m.euler_integrate = self

    def __call__(self, denoise_fn, noise, num_steps=None, **kw):
        self.fn = denoise_fn
        self.out = self.orig(denoise_fn, noise, num_steps, **kw)
        return self.out


EXPERT_PARAM_MARKERS = ("gemma_expert", "action_in_proj", "action_out_proj", "action_time_mlp", "state_proj")


def verify_weights(policy, path):
    """Check that the policy's parameters are the checkpoint's, tensor by tensor.

    LeRobot's PI0Policy.from_pretrained catches load errors, prints a warning and returns the
    model anyway, possibly with random weights. A Phase 2 result on random weights mislabelled as
    trained would be worthless, so we compare every checkpoint tensor with the loaded parameter,
    mapping keys the way from_pretrained does (time_mlp_* -> action_time_mlp_*, "model." prefix).
    Stops if any tensor differs, or if an action-expert parameter is not in the checkpoint.
    """
    from safetensors import safe_open

    params = dict(policy.named_parameters())
    checked, bad = set(), []
    with safe_open(path, framework="pt") as f:
        for key in f.keys():
            k = key
            if k.startswith("time_mlp_in."):
                k = k.replace("time_mlp_in.", "action_time_mlp_in.")
            elif k.startswith("time_mlp_out."):
                k = k.replace("time_mlp_out.", "action_time_mlp_out.")
            if not k.startswith("model."):
                k = "model." + k
            p = params.get(k)
            if p is None:
                continue
            t = f.get_tensor(key)
            if t.shape != p.shape or not torch.equal(t.to(p.dtype), p.detach().cpu()):
                bad.append(k)
            checked.add(k)
    uncovered = [n for n in params if n not in checked]
    expert_uncovered = [n for n in uncovered if any(m in n for m in EXPERT_PARAM_MARKERS)]
    n_expert = sum(1 for n in params if any(m in n for m in EXPERT_PARAM_MARKERS))
    n_bad_expert = sum(1 for n in bad if any(m in n for m in EXPERT_PARAM_MARKERS))
    print(f"weight check: {len(checked) - len(bad)}/{len(params)} parameters equal the checkpoint "
          f"({n_expert - len(expert_uncovered) - n_bad_expert}/{n_expert} action-expert); "
          f"{len(bad)} differ; not in checkpoint: {uncovered[:5]}{' ...' if len(uncovered) > 5 else ''}",
          flush=True)
    if bad or expert_uncovered or n_expert == 0:
        raise SystemExit(f"weight check failed: differ {bad[:5]}, expert params missing {expert_uncovered[:5]}")


def straightness(f, xs, d):
    """How much the velocity changes along the trajectory (see the Phase 2 notes):
    cosine of each step's velocity with step 0's, and |dv|/|v| per |dx|/|x| at step 0."""
    vs = f(xs[:-1], torch.arange(d))
    v0 = vs[0].flatten()
    cos = [float(torch.dot(v.flatten(), v0) / (v.norm() * v0.norm())) for v in vs]
    g = torch.Generator(device=xs.device).manual_seed(0)
    dx = 0.01 * torch.randn(xs[0].shape, generator=g, device=xs.device)
    v1 = f((xs[0] + dx)[None], torch.tensor([0]))[0]
    sens = float((v1 - vs[0]).norm() / vs[0].norm() / (dx.norm() / xs[0].norm()))
    return cos, sens


class Pi0:
    """Loaded pi0 + processor + dataset, with the euler_integrate hook installed.

    pi0.velocity(frame_index, noise_seed) runs LeRobot's own sampler on that frame (the reference)
    and returns (f, x0, seq): our velocity function f(x [n,H,A], ks [n]) for the given d, the noise
    x0 [H, A], and the sequential trajectory (our W = 1 run, self-checked against LeRobot's).
    """

    def __init__(self, args):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi0 import PI0Policy
        from transformers.utils import cached_file
        import lerobot

        torch.set_grad_enabled(False)
        self.dev = torch.device(args.device)
        t0 = time.time()
        self.hook = Hook()
        # strict=False: the checkpoint carries 6 old normalisation buffers the current class does not
        # have (normalisation now lives in the processor). With strict=True LeRobot raises internally,
        # prints "Could not load state dict" and continues; verify_weights checks the result either way.
        policy = PI0Policy.from_pretrained(args.model, strict=False)
        verify_weights(policy, cached_file(args.model, "model.safetensors"))
        self.policy = policy.to(self.dev).eval()
        self.pre, _ = make_pre_post_processors(
            policy.config, args.model, preprocessor_overrides={"device_processor": {"device": str(self.dev)}})
        self.ds = LeRobotDataset(args.dataset, episodes=args.episodes)
        cfg = policy.config
        self.H, self.A = cfg.chunk_size, cfg.max_action_dim
        self.a_real = cfg.output_features["action"].shape[0]
        self.d0 = cfg.num_inference_steps
        print(f"lerobot {getattr(lerobot, '__version__', '?')}, model {args.model}, dtype "
              f"{next(policy.parameters()).dtype}, chunk {self.H}x{self.A} (real action dim {self.a_real}), "
              f"d = {self.d0}, {len(self.ds)} frames, load {time.time() - t0:.0f}s", flush=True)

    def episode_of(self, item):
        return int(item["episode_index"])

    def denoise_fn(self, item, noise_seed):
        """Run LeRobot's sampler on a dataset item; return its velocity fn, x0 and LeRobot's actions."""
        batch = self.pre(dict(item))
        g = torch.Generator(device=self.dev).manual_seed(noise_seed)
        noise = torch.randn(1, self.H, self.A, generator=g, device=self.dev)
        actions = self.policy.predict_action_chunk(batch, noise=noise)      # LeRobot's own loop
        return self.hook.fn, noise[0].float(), actions[0].float()

    def velocity(self, fn, d):
        dev = self.dev

        def f(x, ks):   # our step k is at t = 1 + k * (-1/d), as in euler_integrate
            return torch.cat([fn(x[i:i + 1], torch.full((1,), 1.0 + int(k) * (-1.0 / d),
                                                            device=dev, dtype=torch.float32))
                              for i, k in enumerate(ks)]).float()
        return f

    def sequential(self, f, x0, d, lerobot_actions=None):
        """Our W = 1 run (== sequential Euler); self-checked against LeRobot's output when given."""
        seq = picard_solve(f, x0, d, 1, 0.0)
        if lerobot_actions is not None and d == self.d0:
            check = rel(seq.xs[-1, :, :self.a_real], lerobot_actions)
            if check > 1e-4:
                raise SystemExit(f"self-check failed: our sequential != LeRobot's (rel {check:.2e})")
        return seq


def run(args):
    t_start = time.time()
    pi0 = Pi0(args)
    ds, a_real = pi0.ds, pi0.a_real

    os.makedirs(args.out, exist_ok=True)
    runs_path = os.path.join(args.out, "runs.csv")
    diag_path = os.path.join(args.out, "straightness.csv")
    new_files = not os.path.exists(runs_path)
    runs_f, diag_f = open(runs_path, "a", newline=""), open(diag_path, "a", newline="")
    runs_w = csv.writer(runs_f)
    diag_w = csv.writer(diag_f)
    if new_files:
        runs_w.writerow(["model", "obs", "frame", "noise_seed", "d", "W", "tol", "init", "R", "nfe",
                         "action_err", "action_err_real", "traj_err", "speedup_pred", "windows"])
        diag_w.writerow(["model", "obs", "frame", "noise_seed", "d", "sensitivity", "cos_v0"])

    n = min(args.num_obs, len(ds))
    frames = [round(i * (len(ds) - 1) / max(n - 1, 1)) for i in range(n)]
    for obs, fi in enumerate(frames):
        if time.time() - t_start > args.time_limit * 60:
            print(f"time limit reached after {obs} observations; results so far are saved", flush=True)
            break
        item = ds[fi]
        for ns in args.noise_seeds:
            fn, x0, lerobot_actions = pi0.denoise_fn(item, ns)
            for d in args.d:
                f = pi0.velocity(fn, d)
                seq = pi0.sequential(f, x0, d, lerobot_actions)
                cos, sens = straightness(f, seq.xs, d)
                diag_w.writerow([args.model, obs, fi, ns, d, f"{sens:.4f}", " ".join(f"{c:.3f}" for c in cos)])
                for W in [w for w in args.W if w <= d]:
                    for init in args.init:
                        for tol in args.tol:
                            r = picard_solve(f, x0, d, W, tol, init=init)
                            runs_w.writerow([
                                args.model, obs, fi, ns, d, W, tol, init, r.rounds, r.nfe,
                                f"{rel(r.xs[-1], seq.xs[-1]):.3e}",
                                f"{rel(r.xs[-1, :, :a_real], seq.xs[-1, :, :a_real]):.3e}",
                                f"{rel(r.xs, seq.xs):.3e}",
                                f"{predicted_speedup(d, r.windows):.4f}",
                                " ".join(f"{s}-{e}" for s, e in r.windows)])
                runs_f.flush()
                diag_f.flush()
                print(f"obs {obs + 1}/{n} frame {fi} noise {ns} d={d}: sensitivity {sens:.2f}, "
                      f"cos(v_k, v_0) min {min(cos):.2f}  ({time.time() - t_start:.0f}s)", flush=True)
    runs_f.close()
    diag_f.close()
    print(f"done -> {args.out}/", flush=True)
    summarise_dir(args.out)


def summarise_dir(out):
    """runs.csv -> summary.csv + the three Phase 2 plots + a short table (CPU, no lerobot needed)."""
    from study_convergence import plot, summarise, write_csv
    with open(os.path.join(out, "runs.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("d", "W", "R", "nfe"):
            r[k] = int(r[k])
        for k in ("tol", "action_err", "action_err_real", "traj_err", "speedup_pred"):
            r[k] = float(r[k])
    summary = summarise(rows)
    write_csv(os.path.join(out, "summary.csv"), summary)
    ds = sorted({s["d"] for s in summary})
    try:
        plot(summary, out, d=10 if 10 in ds else ds[0], init="copy", plot_W=[2, 5, 10])
    except ImportError as e:   # the Euler venv may lack matplotlib; the table below still prints
        print(f"plots skipped ({e}); run --summarise locally to draw them")
    n_obs = len({(r["obs"], r["noise_seed"]) for r in rows})
    print(f"{n_obs} observation/noise pairs; summary -> {out}/summary.csv")
    print(f"{'d':>3} {'W':>3} {'init':>11} {'tol':>7} | {'R med':>5} {'[min,max]':>9} | {'act err':>8} | {'speedup':>7}")
    for s in summary:
        rng = f"[{s['R_min']},{s['R_max']}]"
        print(f"{s['d']:>3} {s['W']:>3} {s['init']:>11} {s['tol']:>7.0e} | {s['R_median']:>5g} {rng:>9} | "
              f"{s['action_err_median']:>8.1e} | {s['speedup_pred_median']:>6.2f}x")
    with open(os.path.join(out, "straightness.csv")) as f:
        diag = list(csv.DictReader(f))
    sens = sorted(float(r["sensitivity"]) for r in diag)
    cmin = sorted(min(float(c) for c in r["cos_v0"].split()) for r in diag)
    print(f"straightness: sensitivity median {sens[len(sens) // 2]:.2f}, "
          f"min cos(v_k, v_0) median {cmin[len(cmin) // 2]:.2f}  (random small model: 1.98, ~0.1)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--episodes", type=int, nargs="+", default=DEFAULT_EPISODES)
    ap.add_argument("--num-obs", type=int, default=16, help="observations (frames) to test")
    ap.add_argument("--noise-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--d", type=int, nargs="+", default=[10])
    ap.add_argument("--W", type=int, nargs="+", default=[2, 3, 5, 10])
    ap.add_argument("--tol", type=float, nargs="+", default=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3])
    ap.add_argument("--init", nargs="+", default=["copy", "extrapolate"], choices=["copy", "extrapolate"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--time-limit", type=float, default=35.0,
                    help="minutes; stop starting new observations after this (Euler jobs are 45 min)")
    ap.add_argument("--out", default=os.path.join("results", "phase2", "pi0_libero"))
    ap.add_argument("--prefetch", action="store_true", help="only download model, tokenizer, episodes")
    ap.add_argument("--summarise", action="store_true", help="only summarise <out>/runs.csv")
    args = ap.parse_args()
    if args.prefetch:
        prefetch(args)
    elif args.summarise:
        summarise_dir(args.out)
    else:
        run(args)


if __name__ == "__main__":
    sys.exit(main())
