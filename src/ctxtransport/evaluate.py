"""Evaluate one organism: accuracy, test subspace, per-step metrics and holonomy.

The same code path measures the hand-built model and the trained ones.
"""

from __future__ import annotations

import torch

from . import geometry, tasks


def _stats(x: torch.Tensor) -> dict:
    return {
        "median": float(x.median()),
        "q90": float(x.quantile(0.9)) if x.numel() < 2 ** 24 else float("nan"),
        "max": float(x.max()),
        "min": float(x.min()),
    }


@torch.no_grad()
def evaluate_model(model, task: tasks.Task, seed: int = 0, n_seq: int = 512, length: int = 24,
                   max_loop_len: int = 8, base_states=None, rel_cutoff: float = 1e-3):
    """Returns (summary, raw). summary is JSON-serialisable; raw holds the per-sample tensors.

    base_states: task states whose centroid is used as a base point for holonomy.
    Default is the start state only. Pass max_loop_len=0 to skip holonomy.
    """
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
           "loops": {}}

    if task.is_group and max_loop_len > 0:
        summary["holonomy"] = {}
        for s in ([task.start] if base_states is None else base_states):
            loops = geometry.loop_holonomy(model, task, sub.basis, cents["centroids"][s], s, fbar,
                                           min_between, max_len=max_loop_len)
            raw["loops"][s] = loops
            summary["holonomy"][str(s)] = geometry.summarise_holonomy(loops)
    return summary, raw
