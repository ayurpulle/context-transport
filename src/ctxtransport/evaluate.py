"""Evaluate one organism: accuracy, test subspace, per-step metrics and holonomy.

The same code path measures the hand-built model and the trained ones.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from . import geometry, tasks
from .organisms import OrthRNN, TanhRNN

SIGMAS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)


def _stats(x: torch.Tensor) -> dict:
    """Median, 90th percentile, max and min over the defined entries, and the share that is undefined (NaN)."""
    ok = x[~torch.isnan(x)]
    if ok.numel() == 0:
        return {"median": None, "q90": None, "max": None, "min": None, "undefined_share": 1.0}
    return {
        "median": float(ok.median()),
        "q90": float(ok.sort().values[int(0.9 * (ok.numel() - 1))]),
        "max": float(ok.max()),
        "min": float(ok.min()),
        "undefined_share": 1 - ok.numel() / x.numel(),
    }


@torch.no_grad()
def evaluate_model(model, task: tasks.Task, seed: int = 0, n_seq: int = 512, length: int = 24,
                   max_loop_len: int = 8, base_states=None, rel_cutoff: float = 1e-3):
    """Returns (summary, raw). summary is JSON-serialisable; raw holds the per-sample tensors.

    base_states: task states whose centroid is used as a base point for holonomy.
    Default is the start state only. Pass max_loop_len=0 to skip holonomy.
    """
    with model.cached():
        return _evaluate(model, task, seed, n_seq, length, max_loop_len, base_states, rel_cutoff)


def _evaluate(model, task, seed, n_seq, length, max_loop_len, base_states, rel_cutoff):
    generator = torch.Generator().manual_seed(seed)
    data = geometry.collect(model, task, n_seq, length, generator)
    accuracy = float((data["logits_next"].argmax(dim=-1) == data["s_next"]).double().mean())
    cents = geometry.state_centroids(data["h_next"], data["s_next"], task.n_states)
    sub, fbar, min_between = geometry.model_subspace(model, cents["centroids"], rel_cutoff)
    steps = geometry.step_metrics(model, sub.basis, data["h"], data["tok"])
    pairs = torch.unique(data["s"] * task.n_tokens + data["tok"])
    raw_rank = int(torch.linalg.matrix_rank(data["h_next"] - data["h_next"].mean(dim=0)))

    summary = {
        "task": task.name,
        "accuracy": accuracy,
        "r": sub.r,
        "mu": sub.mu[: min(8, len(sub.mu))].tolist(),
        "mu_gap": sub.gap,
        "raw_state_span_rank": raw_rank,
        "within_over_between": cents["within"] / cents["between"],
        "min_between_fisher_distance": min_between,
        "pairs_covered": int(pairs.numel()),
        "pairs_total": task.n_states * task.n_tokens,
        "delta": _stats(steps["delta"]),
        "q_eig_min": _stats(steps["q_eigs"][:, 0]),
        "q_eig_max": _stats(steps["q_eigs"][:, -1]),
        "leakage": _stats(steps["leakage"]),
        "fisher_min_eig_on_D": float(steps["fisher_min_eig"].min()),
    }
    raw = {"data": data, "steps": steps, "subspace": sub, "fbar": fbar, "centroids": cents["centroids"],
           "min_between": min_between, "loops": {}}

    if task.is_group and max_loop_len > 0:
        summary["holonomy"] = {}
        for s in ([task.start] if base_states is None else base_states):
            loops = geometry.loop_holonomy(model, task, sub.basis, cents["centroids"][s], s, fbar,
                                           min_between, max_len=max_loop_len)
            raw["loops"][s] = loops
            summary["holonomy"][str(s)] = geometry.summarise_holonomy(loops)
    return summary, raw


def sigma50(sigmas, accuracies):
    """Noise level at which accuracy crosses 50%, interpolated in log sigma (linearly below the first non-zero level).

    Returns (value, status): status is "below" if accuracy is under 50% with no
    noise (value 0), "above" if it never drops under 50% on the grid (value None),
    else "crossed".
    """
    if accuracies[0] < 0.5:
        return 0.0, "below"
    for i in range(1, len(sigmas)):
        if accuracies[i] < 0.5:
            lo, hi, a_lo, a_hi = sigmas[i - 1], sigmas[i], accuracies[i - 1], accuracies[i]
            frac = (a_lo - 0.5) / (a_lo - a_hi)
            if lo == 0:
                return frac * hi, "crossed"
            return math.exp(math.log(lo) + frac * (math.log(hi) - math.log(lo))), "crossed"
    return None, "above"


def state_noise(raw: dict, sigma: float, batch: int, generator: torch.Generator) -> torch.Tensor:
    """Gaussian noise in D whose root-mean-square norm, in the mean Fisher metric, is sigma * min_between."""
    sub = raw["subspace"]
    v = geometry.whitened_basis(raw["fbar"], sub.basis)
    scale = sigma * raw["min_between"] / math.sqrt(sub.r)
    return scale * torch.randn(batch, sub.r, generator=generator) @ v.T


@torch.no_grad()
def robustness(model, task: tasks.Task, raw: dict, sigmas=SIGMAS, length: int = 200, n_seq: int = 512,
               seed: int = 1) -> dict:
    """Accuracy over steps 150-200 with noise added to the state in D after every step.

    The noise has root-mean-square Fisher norm sigma * (smallest between-state
    Fisher distance), whatever the dimension r of D. sigma = 0 is plain
    long-horizon accuracy.
    """
    generator = torch.Generator().manual_seed(seed)
    accuracies = []
    with model.cached():
        for sigma in sigmas:
            noise = (lambda batch: state_noise(raw, sigma, batch, generator)) if sigma > 0 else None
            tokens, states = tasks.sample(task, n_seq, length, generator)
            hidden = model.run(tokens, noise)
            pred = model.logits(hidden[:, -50:]).argmax(dim=-1)
            accuracies.append(float((pred == states[:, -50:]).double().mean()))
    value, status = sigma50(sigmas, accuracies)
    return {"sigmas": list(sigmas), "accuracy": accuracies, "accuracy_at_200_steps": accuracies[0],
            "sigma50": value, "sigma50_status": status}


@torch.no_grad()
def amplitude(model, raw: dict) -> dict:
    """How the model sits in its nonlinearity: state radius, tanh slope, readout norm."""
    cents = raw["centroids"]
    out = {"centroid_radius": float((cents - cents.mean(dim=0)).norm(dim=1).mean()),
           "readout_norm": float(model.readout_weight.norm())}
    if isinstance(model, TanhRNN):
        slope = 1 - raw["data"]["h_next"] ** 2
        out["tanh_slope_mean"] = float(slope.mean())
        out["tanh_slope_min"] = float(slope.min())
    return out


@torch.no_grad()
def characters(model, raw: dict) -> dict:
    """Which representation of the cube group a linear organism uses on D.

    For one word per conjugacy class, the trace on D of the product of its
    transition matrices; then the multiplicity of each irreducible character.
    Only meaningful for organisms whose transport does not depend on the state.
    """
    # Project with the mean Fisher, not the Euclidean B^T: D can carry components the readout
    # cannot see, and those must not contribute to the trace.
    v = geometry.whitened_basis(raw["fbar"], raw["subspace"].basis)
    left = v.T @ raw["fbar"]
    w = model.transitions()
    traces = []
    for name in tasks.CLASSES:
        prod = torch.eye(model.d)
        for t in tasks.CLASS_WORDS[name]:
            prod = w[t] @ prod
        traces.append(float(torch.trace(left @ prod @ v)))
    mult = {irrep: sum(n * x * c for n, x, c in zip(tasks.CLASS_SIZES, traces, chi)) / 24
            for irrep, chi in tasks.CHARACTERS.items()}
    return {"traces": dict(zip(tasks.CLASSES, traces)), "multiplicities": mult}


def evaluate_checkpoint(path: Path, max_loop_len: int = 8) -> dict:
    """Everything the plan reports for one trained model."""
    from . import train

    model, cfg, logs = train.load(path)
    task = train.make_task(cfg.task)
    summary, raw = evaluate_model(model, task, max_loop_len=max_loop_len)
    summary["robustness"] = robustness(model, task, raw)
    summary["amplitude"] = amplitude(model, raw)
    if isinstance(model, OrthRNN) and task.is_group:
        with model.cached():
            summary["characters"] = characters(model, raw)
    if task.name == "reset":
        tok = raw["data"]["tok"]
        delta = raw["steps"]["delta"]
        summary["delta_reset_tokens"] = _stats(delta[tok < tasks.N_STATES])
        summary["delta_keep_token"] = _stats(delta[tok == tasks.N_STATES])
    summary["config"] = cfg.__dict__.copy()
    summary["final_train_loss"] = logs["penalty"][-1]["loss"] if logs.get("penalty") else logs["base"][-1]["loss"]
    return summary
