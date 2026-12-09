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
    assert [v["pushes_toward"] for v in out.values()] == ["+x", "+y", "-x"]
    for v in out.values():
        assert v["kl_ratio_to_original"] == pytest.approx(1.0, abs=1e-9)
        assert v["share_pushing_toward_expected"] == 1.0
        assert v["return_gap_over_between_state_distance"] < 1e-9


def test_large_vector_is_scaled_to_the_target_kl():
    _, run = _run(HandBuilt.cube(2.0))
    assert run["kl_large_transported"][0] == pytest.approx(math.log(steering.KL_LARGE), abs=0.05)
