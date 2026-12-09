"""Milestone 1: measure the hand-built organisms and check every 'done when' criterion.

    uv run python scripts/run_m1.py

Writes results/m1/metrics.json and exits non-zero if a criterion fails.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from ctxtransport import geometry as geo
from ctxtransport import tasks
from ctxtransport.evaluate import evaluate_model
from ctxtransport.organisms import HandBuilt, Reparameterised

OUT = Path(__file__).resolve().parents[1] / "results" / "m1"
TASK = tasks.cube_task()
MAX_LOOP_LEN = 8
ANGLES_3 = {"0": [0, 0, 0], "1": [-90, 0, 90], "2": [0, 180, 180], "3": [-90, 0, 90]}
ANGLES_5 = {"0": [0, 0, 0, 0, 0], "1": [-90, 0, 0, 90, 180], "2": [0, 0, 0, 180, 180], "3": [-90, 0, 0, 90, 180]}

criteria = []


def check(name: str, value, ok: bool, need: str):
    criteria.append({"criterion": name, "value": value, "required": need, "pass": bool(ok)})


def angle_error(holonomy: dict, expected: dict) -> float:
    worst = 0.0
    for base in holonomy.values():
        if not base.get("all_elements_seen"):
            return float("inf")
        for k, element in base["elements"].items():
            worst = max(worst, max(abs(a - b) for a, b in zip(element["angles_deg"], expected[k])))
    return worst


def worst(holonomy: dict, key: str) -> float:
    return max(base[key] for base in holonomy.values())


def distinct_states(raw) -> int:
    return int(torch.unique(torch.round(raw["data"]["h_next"], decimals=8), dim=0).shape[0])


def main():
    started = time.time()
    results = {}

    # 1. Exact rho_3 model, three inverse temperatures, holonomy at all six base states.
    for beta in (0.5, 2.0, 5.0):
        summary, _ = evaluate_model(HandBuilt.cube(beta), TASK, max_loop_len=MAX_LOOP_LEN,
                                    base_states=range(6))
        results[f"exact_beta_{beta}"] = summary
        hol = summary["holonomy"]
        tag = f"exact beta={beta}"
        check(f"{tag}: all 36 (state, token) pairs measured", summary["pairs_covered"], summary["pairs_covered"] == 36, "36")
        check(f"{tag}: max defect", summary["delta"]["max"], summary["delta"]["max"] < 1e-10, "< 1e-10")
        check(f"{tag}: whitened holonomy orthogonal (max over loops)", worst(hol, "fisher_orthogonality_error_max"),
              worst(hol, "fisher_orthogonality_error_max") < 1e-10, "< 1e-10")
        check(f"{tag}: holonomy angles vs {{0, +-90, 180}} by stabiliser element (deg)", angle_error(hol, ANGLES_3),
              angle_error(hol, ANGLES_3) < 1e-6, "< 1e-6")
        check(f"{tag}: every loop closes", [b["n_used"] for b in hol.values()],
              all(b["n_used"] == b["n_loops"] for b in hol.values()), "n_used == n_loops")

    # 2. Sanity break: dynamics S rho S^-1 from S h0, readout unchanged.
    g = torch.Generator().manual_seed(0)
    s = torch.eye(3) + 0.25 * torch.randn(3, 3, generator=g)
    broken = HandBuilt.cube(2.0).conjugate_dynamics(s)
    summary, raw = evaluate_model(broken, TASK, max_loop_len=MAX_LOOP_LEN)
    results["sanity_break"] = summary
    hol = summary["holonomy"][str(tasks.START)]
    moduli_error = max(abs(hol["loop_moduli_min"] - 1), abs(hol["loop_moduli_max"] - 1))
    check("sanity break: distinct states", distinct_states(raw), distinct_states(raw) == 6, "6")
    check("sanity break: accuracy", summary["accuracy"], summary["accuracy"] == 1.0, "1.0")
    check("sanity break: median defect", summary["delta"]["median"], summary["delta"]["median"] > 0.5, "> 0.5")
    check("sanity break: loop eigenvalue moduli, distance from 1", moduli_error, moduli_error < 1e-9, "< 1e-9")
    check("sanity break: some metric is compatible (residual)", hol["some_metric_residual"],
          hol["some_metric_residual"] < 0.05, "< 0.05")
    check("sanity break: Fisher metric is not compatible (median loop orthogonality error)",
          hol["fisher_orthogonality_error_median"], hol["fisher_orthogonality_error_median"] > 0.05, "> 0.05")

    # 3. Coordinate invariance, on the exact model and on the sanity break (where the numbers are not zero).
    g = torch.Generator().manual_seed(1)
    a = torch.randn(3, 3, generator=g) + 2 * torch.eye(3)
    for tag, model in (("exact", HandBuilt.cube(2.0)), ("sanity break", broken)):
        s1, r1 = evaluate_model(model, TASK, max_loop_len=MAX_LOOP_LEN)
        s2, r2 = evaluate_model(Reparameterised(model, a), TASK, max_loop_len=MAX_LOOP_LEN)
        d_delta = float((r1["steps"]["delta"] - r2["steps"]["delta"]).abs().max())
        l1, l2 = r1["loops"][tasks.START], r2["loops"][tasks.START]
        m1, m2 = torch.linalg.eigvals(l1["hol"]).abs().sort().values, torch.linalg.eigvals(l2["hol"]).abs().sort().values
        d_hol = max(float((m1 - m2).abs().max()),
                    float((geo.orthogonality_error(l1["hol"]) - geo.orthogonality_error(l2["hol"])).abs().max()))
        check(f"invariance under h -> A h ({tag}): change in defect", d_delta, d_delta < 1e-9, "< 1e-9")
        check(f"invariance under h -> A h ({tag}): change in holonomy spectra", d_hol, d_hol < 1e-9, "< 1e-9")
    results["invariance_cond_A"] = float(torch.linalg.cond(a))

    # 4. Exact model embedded in R^32 with 29 rotating dimensions the readout ignores.
    summary, _ = evaluate_model(HandBuilt.cube(2.0).embed(32, seed=0), TASK, max_loop_len=MAX_LOOP_LEN)
    results["embedded_32"] = summary
    check("embedded R^32: rank of the raw state span", summary["raw_state_span_rank"],
          summary["raw_state_span_rank"] == 32, "32")
    check("embedded R^32: r", summary["r"], summary["r"] == 3, "3")
    check("embedded R^32: max defect", summary["delta"]["max"], summary["delta"]["max"] < 1e-10, "< 1e-10")
    check("embedded R^32: holonomy angles (deg)", angle_error(summary["holonomy"], ANGLES_3),
          angle_error(summary["holonomy"], ANGLES_3) < 1e-6, "< 1e-6")

    # 5. Added after the cold read: the 5-dimensional exact solution, and a fixture where the cutoff matters.
    summary, _ = evaluate_model(HandBuilt.cube_simplex(2.0, 1.5), TASK, max_loop_len=MAX_LOOP_LEN)
    results["simplex_r5"] = summary
    check("2 + rho_3 model: r", summary["r"], summary["r"] == 5, "5")
    check("2 + rho_3 model: max defect", summary["delta"]["max"], summary["delta"]["max"] < 1e-10, "< 1e-10")
    check("2 + rho_3 model: holonomy angles (deg)", angle_error(summary["holonomy"], ANGLES_5),
          angle_error(summary["holonomy"], ANGLES_5) < 1e-6, "< 1e-6")
    summary, _ = evaluate_model(HandBuilt.cube_simplex(2.0, 1.5, axis_scale=1e-3), TASK, max_loop_len=MAX_LOOP_LEN)
    results["cutoff_fixture"] = summary
    check("cutoff fixture (rank-5 Fisher, two directions barely separate the states): r", summary["r"],
          summary["r"] == 3, "3")
    check("cutoff fixture: max defect", summary["delta"]["max"], summary["delta"]["max"] < 1e-10, "< 1e-10")

    OUT.mkdir(parents=True, exist_ok=True)
    passed = all(c["pass"] for c in criteria)
    payload = {"milestone": "M1", "passed": passed, "max_loop_len": MAX_LOOP_LEN,
               "seconds": round(time.time() - started, 1), "criteria": criteria, "models": results}
    (OUT / "metrics.json").write_text(json.dumps(payload, indent=1))
    for c in criteria:
        value = f"{c['value']:.3g}" if isinstance(c["value"], float) else str(c["value"])
        print(f"{'PASS' if c['pass'] else 'FAIL'}  {c['criterion']}: {value}  (need {c['required']})")
    print(f"\n{sum(c['pass'] for c in criteria)}/{len(criteria)} criteria pass; wrote {OUT / 'metrics.json'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
