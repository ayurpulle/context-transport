"""Run training-and-evaluation jobs in parallel, skipping any whose result file already exists.

A job is a dict:
    out        path of the metrics JSON to write (its existence marks the job done)
    ckpt       path of the final checkpoint
    base_ckpt  path of the base-stage checkpoint, shared by jobs with the same seed
    config     train.Config fields for the final model
    penalty_stage  whether to run the second stage (also at lam = 0) after the base stage
    probe      whether to log the defect during the base stage
    max_loop_len   loop length for holonomy
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F


def _init_worker():
    torch.set_num_threads(1)


def _defect_probe(task, cfg):
    from . import geometry

    generator = torch.Generator().manual_seed(30_000 + cfg.seed)

    @torch.no_grad()
    def probe(model):
        with model.cached():
            data = geometry.collect(model, task, 128, cfg.length, generator)
            cents = geometry.state_centroids(data["h_next"], data["s_next"], task.n_states)
            sub, _, _ = geometry.model_subspace(model, cents["centroids"])
            steps = geometry.step_metrics(model, sub.basis, data["h"], data["tok"])
        loss = F.cross_entropy(data["logits_next"], data["s_next"], label_smoothing=cfg.label_smoothing)
        return {"probe_loss": float(loss), "probe_delta_median": float(steps["delta"].median()), "probe_r": sub.r}

    return probe


def _write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, path)


def train_base_job(job: dict) -> str:
    from . import train

    base_ckpt = Path(job["base_ckpt"])
    if base_ckpt.exists():
        return f"skip base {base_ckpt.name}"
    cfg = replace(train.Config(**job["config"]), lam=0.0, cap_readout=False)
    task = train.make_task(cfg.task)
    started = time.time()
    model, log = train.train_base(cfg, probe=_defect_probe(task, cfg) if job.get("probe") else None)
    tmp = base_ckpt.with_suffix(".tmp")
    train.save(tmp, model, cfg, {"base": log})
    os.replace(tmp, base_ckpt)
    return f"base {base_ckpt.name} {time.time() - started:.0f}s loss {log[-1]['loss']:.4f} acc {log[-1]['accuracy']:.3f}"


def run_job(job: dict) -> str:
    from . import evaluate, train

    out = Path(job["out"])
    if out.exists():
        return f"skip {out.name}"
    started = time.time()
    cfg = train.Config(**job["config"])
    model, _, logs = train.load(Path(job["base_ckpt"]))
    ckpt = Path(job["base_ckpt"])
    if job.get("penalty_stage"):
        logs = {"base": logs["base"], "penalty": train.train_penalty(model, cfg)}
        ckpt = Path(job["ckpt"])
        train.save(ckpt, model, cfg, logs)
    summary = evaluate.evaluate_checkpoint(ckpt, max_loop_len=job.get("max_loop_len", 8))
    summary["logs"] = logs
    summary["seconds"] = round(time.time() - started, 1)
    _write_json(out, summary)
    return (f"{out.name} {summary['seconds']:.0f}s acc {summary['accuracy']:.3f} "
            f"delta {summary['delta']['median']:.4f} r {summary['r']}")


def run_all(jobs: list[dict], workers: int = 6):
    """Base stages first (one per distinct base checkpoint), then every job. Prints one line per finished job."""
    for job in jobs:
        Path(job["base_ckpt"]).parent.mkdir(parents=True, exist_ok=True)
    bases = list({job["base_ckpt"]: job for job in jobs}.values())
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker) as pool:
        for line in pool.imap_unordered(train_base_job, bases):
            print(line, flush=True)
        for line in pool.imap_unordered(run_job, jobs):
            print(line, flush=True)
