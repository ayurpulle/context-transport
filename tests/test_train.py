"""Small end-to-end training checks. Kept tiny: a few seconds in total."""

import torch

from ctxtransport import geometry, train


def _small(**kw):
    return train.Config(kind="tanh", d=16, seed=0, steps=400, batch=64, length=12, penalty_steps=150, basis_every=50, **kw)


def test_base_stage_solves_the_task_and_penalty_lowers_the_defect_under_a_readout_cap():
    cfg = _small(lam=1.0, cap_readout=True)
    model, log = train.train_base(cfg)
    assert log[-1]["accuracy"] > 0.99
    task = train.make_task("cube")

    def median_defect():
        with torch.no_grad(), model.cached():
            data = geometry.collect(model, task, 128, 12, torch.Generator().manual_seed(1))
            cents = geometry.state_centroids(data["h_next"], data["s_next"])
            sub, _, _ = geometry.model_subspace(model, cents["centroids"])
            return float(geometry.step_metrics(model, sub.basis, data["h"], data["tok"])["delta"].median())

    before, cap = median_defect(), float(model.readout_weight.detach().norm())
    plog = train.train_penalty(model, cfg)
    assert plog[-1]["penalty"] < plog[0]["penalty"]
    assert median_defect() < before
    assert float(model.readout_weight.detach().norm()) <= cap * (1 + 1e-9)
    assert max(row["readout_norm"] for row in plog) <= cap * (1 + 1e-9)


def test_penalty_stage_at_zero_strength_is_plain_training():
    cfg = _small(lam=0.0)
    model, _ = train.train_base(cfg)
    plog = train.train_penalty(model, cfg)
    assert all(row["penalty"] == 0 for row in plog)
