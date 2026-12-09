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


def test_three_dimensional_solution_cannot_fit_smoothed_labels():
    """Why training first sits on a plateau: the best 3-dimensional solution is 0.043 nats above the floor.

    In three dimensions the logits at a state are (a, 0, 0, 0, 0, -a): the answer, four side faces, the opposite
    face. Label smoothing asks for equal probability on all five wrong answers, which needs the opposite face
    level with the sides.
    """
    import math

    from scipy.optimize import minimize_scalar

    on, off = 0.9 + 0.1 / 6, 0.1 / 6

    def loss(a):
        log_z = math.log(math.exp(a) + 4 + math.exp(-a))
        return -(on * (a - log_z) + 4 * off * (0 - log_z) + off * (-a - log_z))

    best = minimize_scalar(loss, bounds=(0, 20), method="bounded")
    assert abs(best.fun - train.optimal_loss(0.1) - 0.0434) < 2e-4


def test_penalty_stage_at_zero_strength_is_plain_training():
    cfg = _small(lam=0.0)
    model, _ = train.train_base(cfg)
    plog = train.train_penalty(model, cfg)
    assert all(row["penalty"] == 0 for row in plog)
