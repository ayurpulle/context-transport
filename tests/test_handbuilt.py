"""The hand-built cube organism: the measurement pipeline must report what is known exactly."""

import math

import pytest
import torch

from ctxtransport import geometry as geo
from ctxtransport import tasks
from ctxtransport.evaluate import evaluate_model
from ctxtransport.organisms import HandBuilt, Reparameterised

TASK = tasks.cube_task()
LOOP_LEN = 6  # scripts/run_m1.py uses 8; 6 already reaches all four stabiliser elements
EXPECTED_ANGLES = {"0": [0, 0, 0], "1": [-90, 0, 90], "2": [0, 180, 180], "3": [-90, 0, 90]}


def _break_matrix(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.eye(3) + 0.25 * torch.randn(3, 3, generator=g)


def _n_distinct_states(raw):
    return torch.unique(torch.round(raw["data"]["h_next"], decimals=8), dim=0).shape[0]


@pytest.mark.parametrize("beta", [0.5, 2.0, 5.0])
def test_exact_model_is_a_fisher_isometry_with_c4_holonomy(beta):
    summary, raw = evaluate_model(HandBuilt.cube(beta), TASK, max_loop_len=LOOP_LEN)
    assert summary["accuracy"] == 1.0
    assert summary["r"] == 3
    assert summary["pairs_covered"] == 36
    assert summary["delta"]["max"] < 1e-10
    assert abs(summary["leakage"]["max"]) < 1e-10
    hol = summary["holonomy"][str(tasks.START)]
    assert hol["n_used"] == hol["n_loops"] > 100
    assert hol["all_elements_seen"]
    assert hol["fisher_orthogonality_error_max"] < 1e-10
    assert hol["some_metric_residual"] < 1e-10
    for k, element in hol["elements"].items():
        assert element["path_dependence"] < 1e-10
        assert element["angles_deg"] == pytest.approx(EXPECTED_ANGLES[k], abs=1e-6)


# 2 + rho_3 restricted to C4: the 2 sees a quarter turn as a swap of two axes and a half turn as nothing.
EXPECTED_ANGLES_5 = {"0": [0, 0, 0, 0, 0], "1": [-90, 0, 0, 90, 180], "2": [0, 0, 0, 180, 180],
                     "3": [-90, 0, 0, 90, 180]}


def test_simplex_model_is_an_isometry_with_r_5():
    """The solution trained models are expected to find under label smoothing."""
    summary, _ = evaluate_model(HandBuilt.cube_simplex(2.0, 1.5), TASK, max_loop_len=LOOP_LEN)
    assert summary["accuracy"] == 1.0
    assert summary["r"] == 5
    assert summary["delta"]["max"] < 1e-10
    hol = summary["holonomy"][str(tasks.START)]
    assert hol["fisher_orthogonality_error_max"] < 1e-10
    for k, element in hol["elements"].items():
        assert element["angles_deg"] == pytest.approx(EXPECTED_ANGLES_5[k], abs=1e-6)


def test_cutoff_drops_directions_that_barely_separate_the_states():
    """Rank-5 Fisher, but the states differ by almost nothing along two of the five directions."""
    model = HandBuilt.cube_simplex(2.0, 1.5, axis_scale=1e-3)
    summary, _ = evaluate_model(model, TASK, max_loop_len=LOOP_LEN)
    f = geo.fisher(model.weight, model.logits(model.h0))
    assert torch.linalg.matrix_rank(f) == 5
    assert summary["mu"][3] / summary["mu"][0] < 1e-3 and summary["mu"][3] > 0
    assert summary["r"] == 3
    assert summary["delta"]["max"] < 1e-10
    assert abs(summary["leakage"]["max"]) < 1e-10
    hol = summary["holonomy"][str(tasks.START)]
    for k, element in hol["elements"].items():
        assert element["angles_deg"] == pytest.approx(EXPECTED_ANGLES[k], abs=1e-6)


@pytest.mark.parametrize("beta", [0.5, 2.0, 5.0])
def test_fisher_metric_is_not_euclidean(beta):
    """Isometry is not trivial: F is anisotropic, stiffer along the marked axis than across it."""
    model = HandBuilt.cube(beta)
    ev = torch.linalg.eigvalsh(geo.fisher(model.weight, model.logits(model.h0)))
    assert ev[0] == pytest.approx(float(ev[1]))  # isotropic in the plane C4 rotates
    expected = (1 + 2 * math.cosh(beta)) / (math.cosh(beta) + 2)
    assert float(ev[2] / ev[0]) == pytest.approx(expected, rel=1e-9)
    assert expected > 1.03


def test_sanity_break_separates_some_metric_from_the_fisher_metric():
    model = HandBuilt.cube(2.0).conjugate_dynamics(_break_matrix())
    summary, raw = evaluate_model(model, TASK, max_loop_len=LOOP_LEN)
    assert _n_distinct_states(raw) == 6
    assert summary["accuracy"] == 1.0
    assert summary["delta"]["median"] > 0.5
    hol = summary["holonomy"][str(tasks.START)]
    assert abs(hol["loop_moduli_min"] - 1) < 1e-9 and abs(hol["loop_moduli_max"] - 1) < 1e-9
    assert hol["some_metric_residual"] < 1e-9 and hol["some_metric_conditioning"] > 0.01
    assert hol["fisher_orthogonality_error_median"] > 0.05


def test_sanity_break_without_moving_h0_does_not_close():
    """Why the plan maps h0 -> S h0: otherwise the six states become 24."""
    exact = HandBuilt.cube(2.0)
    s = _break_matrix()
    model = HandBuilt(s @ exact.trans @ torch.linalg.inv(s), exact.weight, exact.h0)
    _, raw = evaluate_model(model, TASK, max_loop_len=0)
    assert _n_distinct_states(raw) == 24


def test_metrics_are_invariant_under_reparameterisation():
    """Checked on the sanity-break model, where delta is far from zero, so equality is informative."""
    model = HandBuilt.cube(2.0).conjugate_dynamics(_break_matrix())
    g = torch.Generator().manual_seed(1)
    a = torch.randn(3, 3, generator=g) + 2 * torch.eye(3)
    s1, r1 = evaluate_model(model, TASK, max_loop_len=LOOP_LEN)
    s2, r2 = evaluate_model(Reparameterised(model, a), TASK, max_loop_len=LOOP_LEN)
    assert r1["steps"]["delta"].median() > 0.5
    assert (r1["steps"]["delta"] - r2["steps"]["delta"]).abs().max() < 1e-9
    assert (r1["steps"]["q_eigs"] - r2["steps"]["q_eigs"]).abs().max() < 1e-9
    l1, l2 = r1["loops"][tasks.START], r2["loops"][tasks.START]
    assert (geo.orthogonality_error(l1["hol"]) - geo.orthogonality_error(l2["hol"])).abs().max() < 1e-9
    h1, h2 = s1["holonomy"][str(tasks.START)], s2["holonomy"][str(tasks.START)]
    for key in ("fisher_orthogonality_error_median", "some_metric_residual", "some_metric_conditioning"):
        assert h1[key] == pytest.approx(h2[key], abs=1e-9)
    for k in "0123":
        assert h1["elements"][k]["moduli"] == pytest.approx(h2["elements"][k]["moduli"], abs=1e-9)


def test_embedded_model_finds_the_three_task_dimensions():
    model = HandBuilt.cube(2.0).embed(32, seed=0)
    summary, raw = evaluate_model(model, TASK, max_loop_len=LOOP_LEN)
    assert summary["raw_state_span_rank"] == 32
    assert summary["r"] == 3 and summary["mu_gap"] > 100
    assert summary["accuracy"] == 1.0
    assert summary["delta"]["max"] < 1e-10
    hol = summary["holonomy"][str(tasks.START)]
    assert hol["n_used"] == hol["n_loops"]
    assert hol["fisher_orthogonality_error_max"] < 1e-10
    for k, element in hol["elements"].items():
        assert element["angles_deg"] == pytest.approx(EXPECTED_ANGLES[k], abs=1e-6)


def test_draft_definition_of_d_is_singular_in_the_embedded_model():
    """The 7 Dec draft took D as the span of state differences with no cutoff. That cannot be whitened."""
    model = HandBuilt.cube(2.0).embed(32, seed=0)
    _, raw = evaluate_model(model, TASK, max_loop_len=0)
    h = raw["data"]["h_next"]
    naive = torch.linalg.svd((h - h[0]).T, full_matrices=False).U
    assert torch.linalg.matrix_rank(h - h[0]) == 32
    f = geo.fisher(model.weight, model.logits(h[0]))
    ev = torch.linalg.eigvalsh(naive.T @ f @ naive)
    assert (ev.abs() < 1e-12).sum() == 29


def test_characters_identify_the_hand_built_representations():
    from ctxtransport.evaluate import characters

    for model, expected in ((HandBuilt.cube(2.0), {"rho3": 1}), (HandBuilt.cube_simplex(2.0, 1.5), {"rho3": 1, "two": 1}),
                            (HandBuilt.cube(2.0).embed(32, seed=0), {"rho3": 1})):
        _, raw = evaluate_model(model, TASK, max_loop_len=0)
        mult = characters(model, raw)["multiplicities"]
        for irrep, value in mult.items():
            assert value == pytest.approx(expected.get(irrep, 0), abs=1e-9)


def test_sigma50_interpolation_and_censoring():
    from ctxtransport.evaluate import sigma50

    assert sigma50([0, 0.1, 0.2], [0.3, 0.2, 0.2]) == (0.0, "below")
    assert sigma50([0, 0.1, 0.2], [1.0, 0.9, 0.8]) == (None, "above")
    value, status = sigma50([0, 0.1, 0.4], [1.0, 0.75, 0.25])
    assert status == "crossed" and value == pytest.approx(0.2)  # halfway in log sigma between 0.1 and 0.4


def test_loops_that_do_not_close_are_not_used():
    """Shrink every step by 10%: the task state returns but the hidden state does not, more so on longer loops."""
    exact = HandBuilt.cube(2.0)
    model = HandBuilt(0.9 * exact.trans, exact.weight, exact.h0)
    summary, raw = evaluate_model(model, TASK, n_seq=64, length=6, max_loop_len=4)
    assert summary["accuracy"] == 1.0
    loops = raw["loops"][tasks.START]
    threshold = 0.1 * raw["min_between"]
    assert 0 < int(loops["used"].sum()) < loops["used"].numel()
    assert loops["gap"][loops["used"]].max() <= threshold < loops["gap"][~loops["used"]].min()
    # The loops that survive are the two one-step loops (a quarter turn about the marked axis, either way).
    assert sorted(loops["turns"][loops["used"]].tolist()) == [1, 3]
    assert summary["holonomy"][str(tasks.START)]["n_used"] == 2


def test_robustness_noise_has_the_stated_fisher_norm():
    from ctxtransport.evaluate import state_noise

    for model in (HandBuilt.cube(2.0), HandBuilt.cube_simplex(2.0, 1.5), HandBuilt.cube(2.0).embed(32, seed=0)):
        _, raw = evaluate_model(model, TASK, max_loop_len=0)
        noise = state_noise(raw, 0.1, 200_000, torch.Generator().manual_seed(0))
        rms = torch.einsum("ni,ij,nj->n", noise, raw["fbar"], noise).mean().sqrt()
        assert float(rms) == pytest.approx(0.1 * raw["min_between"], rel=1e-2)
