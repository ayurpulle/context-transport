"""Training: a base stage on the task loss, then an optional stage that adds the defect penalty.

The penalty stage always continues from a trained base model. The test subspace
D is only defined once the six task states have separated, so a penalty from
step 0 would be ill-posed; and continuing from the same base makes every
penalty strength a paired comparison against its own starting point.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from . import geometry, tasks
from .organisms import OrthRNN, TanhRNN

def optimal_loss(label_smoothing: float, n_classes: int = tasks.N_STATES) -> float:
    """Cross-entropy of a model that matches the smoothed targets exactly: the floor of the training loss."""
    off = label_smoothing / n_classes
    on = 1 - label_smoothing + off
    return -(on * math.log(on) + (n_classes - 1) * off * math.log(off))


@dataclass
class Config:
    task: str = "cube"  # cube | reset
    kind: str = "tanh"  # tanh | orth
    d: int = 32
    seed: int = 0
    batch: int = 256
    length: int = 24
    label_smoothing: float = 0.1
    # base stage
    steps: int = 3000
    lr: float = 3e-3
    # penalty stage (also run at lam = 0, so that every model gets the same amount of training)
    lam: float = 0.0
    penalty_steps: int = 3000
    penalty_lr: float = 1e-3
    penalty_lr_final: float = 1e-3  # exponential decay from penalty_lr to this
    penalty_pairs: int = 1024
    basis_every: int = 100
    cap_readout: bool = False  # hold ||W_readout||_F at or below its value at the end of the base stage


def make_task(name: str) -> tasks.Task:
    return {"cube": tasks.cube_task, "reset": tasks.reset_task}[name]()


def build_model(cfg: Config):
    task = make_task(cfg.task)
    cls = {"tanh": TanhRNN, "orth": OrthRNN}[cfg.kind]
    return cls(task.n_tokens, cfg.d, seed=cfg.seed)


def _batch_loss(model, task, cfg: Config, generator):
    tokens, states = tasks.sample(task, cfg.batch, cfg.length, generator)
    hidden = model.run(tokens)
    logits = model.logits(hidden[:, 1:])
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), states.reshape(-1),
                           label_smoothing=cfg.label_smoothing)
    accuracy = (logits.argmax(dim=-1) == states).double().mean()
    return loss, accuracy, hidden, tokens


def train_base(cfg: Config, probe=None, log_every: int = 100):
    """Stage 1: task loss only. Returns (model, log). probe(model) may add entries to each log row."""
    task = make_task(cfg.task)
    model = build_model(cfg)
    generator = torch.Generator().manual_seed(10_000 + cfg.seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    log = []
    for step in range(cfg.steps):
        with model.cached():
            loss, accuracy, _, _ = _batch_loss(model, task, cfg, generator)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == cfg.steps - 1:
            row = {"step": step, "loss": float(loss.detach()), "accuracy": float(accuracy)}
            if probe is not None:
                row.update(probe(model))
            log.append(row)
    return model, log


@torch.no_grad()
def current_basis(model, task, generator, n_seq: int = 256, length: int = 24) -> torch.Tensor:
    with model.cached():
        data = geometry.collect(model, task, n_seq, length, generator)
        cents = geometry.state_centroids(data["h_next"], data["s_next"], task.n_states)
        sub, _, _ = geometry.model_subspace(model, cents["centroids"])
    return sub.basis


def train_penalty(model, cfg: Config, log_every: int = 100):
    """Stage 2: task loss + lam * mean(delta^2) over sampled visited (state, token) pairs. Returns the log."""
    task = make_task(cfg.task)
    generator = torch.Generator().manual_seed(20_000 + cfg.seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.penalty_lr)
    decay = (cfg.penalty_lr_final / cfg.penalty_lr) ** (1 / max(cfg.penalty_steps - 1, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=decay)
    cap = float(model.readout_weight.detach().norm()) if cfg.cap_readout else None
    basis, log = None, []
    for step in range(cfg.penalty_steps):
        if cfg.lam > 0 and step % cfg.basis_every == 0:
            basis = current_basis(model, task, generator)
        with model.cached():
            loss, accuracy, hidden, tokens = _batch_loss(model, task, cfg, generator)
            penalty = torch.zeros(())
            if cfg.lam > 0:
                d = hidden.shape[-1]
                h, h_next, tok = hidden[:, :-1].reshape(-1, d), hidden[:, 1:].reshape(-1, d), tokens.reshape(-1)
                idx = torch.randperm(h.shape[0], generator=generator)[: cfg.penalty_pairs]
                delta = geometry.penalty_defect(model, basis, h[idx], tok[idx], h_next[idx])
                penalty = (delta ** 2).mean()
            total = loss + cfg.lam * penalty
        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()
        if cap is not None:
            with torch.no_grad():
                norm = model.out.weight.norm()
                if norm > cap:
                    model.out.weight.mul_(cap / norm)
        if step % log_every == 0 or step == cfg.penalty_steps - 1:
            log.append({"step": step, "loss": float(loss.detach()), "accuracy": float(accuracy),
                        "penalty": float(penalty.detach()), "readout_norm": float(model.readout_weight.detach().norm())})
    return log


def save(path: Path, model, cfg: Config, logs: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "state_dict": model.state_dict(), "logs": logs}, path)


def load(path: Path):
    blob = torch.load(path, weights_only=False)
    cfg = Config(**blob["config"])
    model = build_model(cfg)
    model.load_state_dict(blob["state_dict"])
    return model, cfg, blob["logs"]
