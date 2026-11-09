"""Sequential Euler sampler (the baseline). t runs 1 -> 0, dt = -1/d.
x_{t+dt} = x_t + dt * v(x_t, t)."""
import torch


@torch.no_grad()
def sample_sequential(model, noise, state, k_pre, v_pre, steps=None, record=False):
    steps = steps or model.c.steps
    dt = -1.0 / steps
    x, t = noise.clone(), 1.0
    xs, vs = [x.clone()], []
    for _ in range(steps):
        v = model.velocity(x, t, state, k_pre, v_pre)
        x = x + dt * v
        t += dt
        if record:
            xs.append(x.clone()); vs.append(v.clone())
    return (x, torch.stack(xs), torch.stack(vs)) if record else x
