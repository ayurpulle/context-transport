"""The payoff test: does a steering vector keep its effect when it is transported by the model's own Jacobians?

A steering vector is fitted at one visited state, then applied after t further
tokens either transported (pushed through the state-update Jacobians along the
way) or fixed (the same vector everywhere). The effect is the KL divergence
between the steered and unsteered output distributions.
"""

from __future__ import annotations

import math

import torch

from . import geometry, tasks

EPS_SMALL = math.sqrt(2e-4)  # KL about 1e-4 nat at the base state
KL_LARGE = 0.3  # nats at the base state; the scale is found per model, since the quadratic estimate is far off here


def _kl_steered(model, h, u):
    """KL(p(h + u) || p(h)) per row."""
    lp, lq = torch.log_softmax(model.logits(h + u), dim=-1), torch.log_softmax(model.logits(h), dim=-1)
    return (lp.exp() * (lp - lq)).sum(dim=-1)


def _scale_for_kl(model, h, v, target: float) -> float:
    """The scale eps at which the mean KL of steering by eps * v equals target, by bisection."""
    lo, hi = 1e-4, 10.0
    if not float(_kl_steered(model, h, lo * v).mean()) < target < float(_kl_steered(model, h, hi * v).mean()):
        raise ValueError(f"no scale between {lo} and {hi} gives a mean KL of {target}")
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if float(_kl_steered(model, h, mid * v).mean()) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def _quad(f, u):
    return 0.5 * torch.einsum("ni,nij,nj->n", u, f, u)


def _cosine(a, b):
    return (a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp(min=1e-300)


def _steering_vector(model, basis, h, target: int):
    """Natural gradient in D toward output `target`, scaled to unit Fisher norm. h: (n, d)."""
    weight = model.readout_weight
    f = geometry.fisher(weight, model.logits(h))
    v_basis = geometry.whitened_basis(f, basis)  # (n, d, r)
    p = torch.softmax(model.logits(h), dim=-1)
    onehot = torch.zeros_like(p)
    onehot[:, target] = 1.0
    grad = (onehot - p) @ weight  # gradient of log p(target | h)
    v = torch.einsum("nir,njr,nj->ni", v_basis, v_basis, grad)
    return v / (2 * _quad(f, v)).sqrt().unsqueeze(-1)


@torch.no_grad()
def steering_run(model, task: tasks.Task, basis: torch.Tensor, n_traj: int = 256, burn: int = 12, horizon: int = 50,
                 seed: int = 0, target: int = 0) -> dict:
    """Transported against fixed steering along random trajectories that start from visited states.

    Base states are visited states whose task state is the start state (+z); the
    vector points toward output `target` (+x, a neighbouring face). Returns, per
    step t = 0..horizon, means over trajectories of log KL for both kinds of
    vector at both scales, and the direction check.

    Each vector is scored in two frames. In the frame of the cube ("cos_*"), the reference is the original
    effect turned with the cube: where an arrow painted on the cube would now point. In the lab frame
    ("lab_*"), the reference is the original effect, unturned: the output the vector was first aimed at.

    Two diagnostics ride along. "projected" transports the vector but, after
    every step, drops the part of it the readout cannot see at the new state
    (the Fisher projection onto D); a difference from plain transport means that
    part later became visible again. "accuracy" is the unsteered model's
    accuracy at each step of the walk.
    """
    assert task.is_group
    with model.cached():
        generator = torch.Generator().manual_seed(seed)
        tokens, states = tasks.sample(task, 12 * n_traj, burn, generator)
        keep = torch.nonzero(states[:, -1] == task.start).squeeze(-1)[:n_traj]
        assert len(keep) == n_traj
        h = model.run(tokens[keep])[:, -1]
        weight = model.readout_weight
        v = _steering_vector(model, basis, h, target)
        u, u_proj = v.clone(), v.clone()
        table, state = torch.as_tensor(task.table), torch.full((n_traj,), task.start, dtype=torch.int64)
        dp0 = torch.einsum("nab,bi,ni->na", geometry.output_cov(model.logits(h)), weight, v)
        ratio = _kl_steered(model, h, 2 * EPS_SMALL * v) / _kl_steered(model, h, EPS_SMALL * v)
        ratio_tenth = _kl_steered(model, h, 0.2 * EPS_SMALL * v) / _kl_steered(model, h, 0.1 * EPS_SMALL * v)
        eps_large = _scale_for_kl(model, h, v, KL_LARGE)
        walk = torch.randint(0, task.n_tokens, (n_traj, horizon), generator=generator)
        mul, perm = torch.as_tensor(tasks.LEFT_MUL), torch.as_tensor(tasks.ELEMENT_PERM)
        g = torch.zeros(n_traj, dtype=torch.int64)
        keys = ("quad_transported", "quad_fixed", "kl_small_transported", "kl_small_fixed", "kl_large_transported",
                "kl_large_fixed", "cos_transported", "cos_fixed", "quad_projected", "accuracy",
                "lab_cos_transported", "lab_cos_fixed", "target_share_transported", "target_share_fixed",
                "arrow_share_transported", "arrow_share_fixed")
        out = {k: [] for k in keys}
        for t in range(horizon + 1):
            f = geometry.fisher(weight, model.logits(h))
            cov = geometry.output_cov(model.logits(h))
            expected = torch.zeros_like(dp0).scatter_(1, perm[g], dp0)  # the original effect, carried by the rotation so far
            for name, vec in (("transported", u), ("fixed", v)):
                out[f"quad_{name}"].append(_quad(f, vec).log().mean())
                out[f"kl_small_{name}"].append(_kl_steered(model, h, EPS_SMALL * vec).clamp(min=1e-300).log().mean())
                out[f"kl_large_{name}"].append(_kl_steered(model, h, eps_large * vec).clamp(min=1e-300).log().mean())
                dp = torch.einsum("nab,bi,ni->na", cov, weight, vec)
                out[f"cos_{name}"].append(_cosine(dp, expected).mean())
                out[f"lab_cos_{name}"].append(_cosine(dp, dp0).mean())
                # Which output gains most: the one first aimed at (lab frame), or the one the painted arrow points to now?
                out[f"target_share_{name}"].append((dp.argmax(dim=-1) == target).double().mean())
                out[f"arrow_share_{name}"].append((dp.argmax(dim=-1) == perm[g][:, target]).double().mean())
            out["quad_projected"].append(_quad(f, u_proj).log().mean())
            out["accuracy"].append((model.logits(h).argmax(dim=-1) == state).double().mean())
            if t < horizon:
                tok = walk[:, t]
                h = model.step(h, tok)
                state = table[state, tok]
                u = model.transport(h, tok, u.unsqueeze(-1)).squeeze(-1)
                u_proj = model.transport(h, tok, u_proj.unsqueeze(-1)).squeeze(-1)
                f_next = geometry.fisher(weight, model.logits(h))
                v_next = geometry.whitened_basis(f_next, basis)
                u_proj = torch.einsum("nir,njr,njk,nk->ni", v_next, v_next, f_next, u_proj)
                g = mul[tok, g]
    result = {k: [float(x) for x in vals] for k, vals in out.items()}
    result["eps_large"] = eps_large
    result["quadratic_ratio"] = float(ratio.mean())
    result["quadratic_ratio_at_a_tenth"] = float(ratio_tenth.mean())
    return result


def slope(log_values, start: int = 0, stop: int | None = None) -> float:
    """Least-squares slope of mean log KL against step, over steps start..stop-1."""
    y = torch.tensor(log_values[start:stop])
    x = torch.arange(len(y), dtype=y.dtype)
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def slope_above(log_values, floor: float) -> float:
    """Slope over the leading steps whose value is above floor: below it a directly computed KL is round-off."""
    stop = next((i for i, x in enumerate(log_values) if x < floor), len(log_values))
    return slope(log_values, stop=stop) if stop >= 3 else float("nan")


def predicted_slope(q_eigs: torch.Tensor, n_dir: int = 64, seed: int = 0) -> float:
    """The one-step change in log KL that the measured Q predicts for a randomly oriented vector in D.

    For a unit vector u in the Fisher-orthonormal basis, one step multiplies the KL
    by u^T Q u. This averages log(u^T Q u) over visited (state, token) pairs and
    over directions u uniform on the sphere; it uses only Q's eigenvalues.

    It is a crude predictor and biased toward steeper decay: a transported vector
    is not randomly oriented, because repeated steps turn it toward the directions
    that decay slowest. The "projected" transport in steering_run composes the
    actual one-step maps on D and has no such bias.
    """
    generator = torch.Generator().manual_seed(seed)
    u = torch.randn(q_eigs.shape[0], n_dir, q_eigs.shape[1], generator=generator)
    u = u / u.norm(dim=-1, keepdim=True)
    return float((u ** 2 * q_eigs.clamp(min=1e-300).unsqueeze(1)).sum(dim=-1).log().mean())


@torch.no_grad()
def two_paths(model, task: tasks.Task, basis: torch.Tensor, fbar: torch.Tensor, min_between: float, n: int = 64,
              burn: int = 12, seed: int = 0, target: int = 0) -> dict:
    """Carry one steering vector from +z back to +z along four loops that differ by a rotation about z.

    The loops apply 0, 1, 2 and 3 quarter turns about the marked axis. Where the
    property holds the transported vectors have the same KL and push toward
    +x, +y, -x and -y respectively: holonomy, not error. In the last loop every turn moves
    the marked face (up, to -y, to -x, back up) and none spins it in place, so its twist is
    not a turn about the marked axis in disguise. It is the walk from the pole to the
    equator, a quarter of the way round, and back.

    "Return gap" is how far the hidden state is from where it started: in the part the readout sees
    (mean Fisher norm, over the distance between neighbouring states) and in all coordinates
    (Euclidean, over the norm of the state).
    """
    loops = {"x then x^-1 (no turn)": [0, 1], "z (quarter turn)": [4], "z z (half turn)": [4, 4],
             "x, z^-1, y (three-quarter turn, every turn moves the face)": [0, 5, 2]}
    expected = {"x then x^-1 (no turn)": 0, "z (quarter turn)": 2, "z z (half turn)": 1,
                "x, z^-1, y (three-quarter turn, every turn moves the face)": 3}
    with model.cached():
        generator = torch.Generator().manual_seed(seed)
        tokens, states = tasks.sample(task, 12 * n, burn, generator)
        keep = torch.nonzero(states[:, -1] == task.start).squeeze(-1)[:n]
        h0 = model.run(tokens[keep])[:, -1]
        weight = model.readout_weight
        v = _steering_vector(model, basis, h0, target)
        kl0 = _quad(geometry.fisher(weight, model.logits(h0)), v)
        out = {}
        for name, word in loops.items():
            h, u = h0, v
            for t in word:
                tok = torch.full((n,), t, dtype=torch.int64)
                h = model.step(h, tok)
                u = model.transport(h, tok, u.unsqueeze(-1)).squeeze(-1)
            dp = torch.einsum("nab,bi,ni->na", geometry.output_cov(model.logits(h)), weight, u)
            gap = torch.einsum("ni,ij,nj->n", h - h0, fbar, h - h0).clamp(min=0).sqrt() / min_between
            out[name] = {
                "kl_ratio_to_original": float((_quad(geometry.fisher(weight, model.logits(h)), u) / kl0).median()),
                "pushes_toward": tasks_output_name(int(dp.mean(dim=0).argmax())),
                "expected": tasks_output_name(expected[name]),
                "share_pushing_toward_expected": float((dp.argmax(dim=-1) == expected[name]).double().mean()),
                "return_gap_over_between_state_distance": float(gap.median()),
                "return_gap_all_coordinates_over_norm": float(((h - h0).norm(dim=1) / h0.norm(dim=1)).median()),
            }
    return out


def tasks_output_name(index: int) -> str:
    return ("+x", "-x", "+y", "-y", "+z", "-z")[index]
