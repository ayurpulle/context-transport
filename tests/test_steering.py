"""Steering on the hand-built models, where the answers are known."""

import math

import pytest
import torch

from ctxtransport import steering, tasks
from ctxtransport.evaluate import evaluate_model
from ctxtransport.organisms import HandBuilt

TASK = tasks.cube_task()


def _run(model):
    _, raw = evaluate_model(model, TASK, max_loop_len=0)
    return raw, steering.steering_run(model, TASK, raw["subspace"].basis, n_traj=64, horizon=30)


@pytest.mark.parametrize("model", [HandBuilt.cube(2.0), HandBuilt.cube_simplex(2.0, 1.5), HandBuilt.cube(2.0).embed(32, seed=0)])
def test_transported_vector_keeps_its_kl_and_its_direction_in_the_exact_models(model):
    raw, run = _run(model)
    assert run["quad_transported"] == pytest.approx([math.log(0.5)] * 31, abs=1e-9)  # unit Fisher norm throughout
    assert abs(steering.slope(run["quad_transported"])) < 1e-10
    assert min(run["cos_transported"]) > 1 - 1e-9
    assert 3.8 < run["quadratic_ratio"] < 4.2
    assert steering.predicted_slope(raw["steps"]["q_eigs"]) == pytest.approx(0, abs=1e-9)
    # Two frames. The carried vector follows the painted arrow; the unchanged one keeps its first target.
    assert min(run["arrow_share_transported"]) == 1.0
    assert min(run["arrow_share_fixed"][1:]) < 0.5 and min(run["target_share_transported"][1:]) < 0.5
    if model.d == 5:
        # With the wrong answers equally likely, the output that gains most from the unchanged vector is always +x.
        # (In the 3-dimensional model the face opposite the answer is so unlikely that a side face can gain more.)
        assert min(run["target_share_fixed"]) == 1.0
    # The fixed vector is the same vector, so its KL changes with the state and its effect is not the rotated original.
    assert max(run["quad_fixed"]) - min(run["quad_fixed"]) > 0.01
    assert min(run["cos_fixed"][1:]) < 0.9


def test_small_scale_kl_matches_the_quadratic_form():
    _, run = _run(HandBuilt.cube(2.0))
    assert run["kl_small_transported"][0] == pytest.approx(math.log(1e-4), abs=0.02)
    assert run["kl_small_transported"] == pytest.approx(
        [q + math.log(steering.EPS_SMALL ** 2) for q in run["quad_transported"]], abs=0.02)


def test_slope_arithmetic_for_a_uniform_contraction():
    """If every step multiplies tangent vectors by 0.9 (Q = 0.81 I), log KL falls by log 0.81 per step."""
    q_eigs = torch.full((100, 3), 0.81)
    assert steering.predicted_slope(q_eigs) == pytest.approx(math.log(0.81), abs=1e-12)
    assert steering.slope([math.log(0.81) * t for t in range(20)]) == pytest.approx(math.log(0.81))


def test_two_paths_give_equal_kl_and_rotated_targets():
    model = HandBuilt.cube(2.0)
    _, raw = evaluate_model(model, TASK, max_loop_len=0)
    out = steering.two_paths(model, TASK, raw["subspace"].basis, raw["fbar"], raw["min_between"])
    assert [v["pushes_toward"] for v in out.values()] == ["+x", "+y", "-x", "-y"]
    for v in out.values():
        assert v["kl_ratio_to_original"] == pytest.approx(1.0, abs=1e-9)
        assert v["share_pushing_toward_expected"] == 1.0
        assert v["return_gap_over_between_state_distance"] < 1e-9
        assert v["return_gap_all_coordinates_over_norm"] < 1e-9


def test_large_vector_is_scaled_to_the_target_kl():
    _, run = _run(HandBuilt.cube(2.0))
    assert run["kl_large_transported"][0] == pytest.approx(math.log(steering.KL_LARGE), abs=0.05)


def test_jacobian_transport_matches_a_real_perturbation_in_a_nonlinear_model():
    """Perturb the state, run both copies forward, and compare with the vector pushed through the Jacobians.

    The hand-built models are linear, where this is trivially true; an untrained tanh network is not.
    """
    from ctxtransport import geometry
    from ctxtransport.organisms import TanhRNN

    model = TanhRNN(n_tokens=6, d=12, seed=3)
    g = torch.Generator().manual_seed(4)
    with torch.no_grad():
        tokens = torch.randint(0, 6, (16, 10), generator=g)
        h = model.run(torch.randint(0, 6, (16, 5), generator=g))[:, -1]
        u = torch.randn(16, 12, generator=g)
        eps = 1e-5
        h_pert = h + eps * u
        for t in range(10):
            tok = tokens[:, t]
            h, h_pert = model.step(h, tok), model.step(h_pert, tok)
            u = model.transport(h, tok, u.unsqueeze(-1)).squeeze(-1)
            f = geometry.fisher(model.readout_weight, model.logits(h))
            quad = 0.5 * eps ** 2 * torch.einsum("ni,nij,nj->n", u, f, u)
            lp, lq = torch.log_softmax(model.logits(h_pert), -1), torch.log_softmax(model.logits(h), -1)
            kl = (lp.exp() * (lp - lq)).sum(-1)
            assert ((h_pert - h - eps * u).norm(dim=1) < 1e-3 * (eps * u).norm(dim=1)).all()
            assert torch.allclose(kl, quad, rtol=2e-2)


def test_slope_above_ignores_round_off():
    values = [-1.0 * t for t in range(10)] + [-300.0, -250.0, -310.0]
    assert steering.slope_above(values, floor=-20.0) == pytest.approx(-1.0)
    assert steering.slope(values) < -10


def test_last_loop_moves_the_face_at_every_turn():
    """The fourth loop must contain no turn about the axis the marked face currently points along."""
    state = TASK.start
    for token in [0, 5, 2]:
        nxt = int(TASK.table[state, token])
        assert nxt != state
        state = nxt
    assert state == TASK.start
