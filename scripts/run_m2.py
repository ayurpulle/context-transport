"""Milestone 2: the orthogonal trained organism, five seeds.

    uv run python scripts/run_m2.py                 # the planned budget, 3,000 steps -> results/m2/
    uv run python scripts/run_m2.py --steps 6000    # a longer budget -> results/m2_6000steps/

Writes seed{n}.json, summary.json and delta_vs_excess_loss.png.
Finished seeds are skipped, so the script can be re-run after an interruption.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ctxtransport import runner, train

ROOT = Path(__file__).resolve().parents[1]
OUT, CKPT = ROOT / "results" / "m2", ROOT / "checkpoints" / "m2"
SEEDS = range(5)


def jobs(steps: int):
    return [{"out": str(OUT / f"seed{s}.json"), "ckpt": str(CKPT / f"seed{s}.pt"), "base_ckpt": str(CKPT / f"seed{s}.pt"),
             "config": {"kind": "orth", "task": "cube", "seed": s, "steps": steps}, "penalty_stage": False, "probe": True}
            for s in SEEDS]


def judge(m: dict) -> list[dict]:
    hol = m["holonomy"]["4"]
    mult = m["characters"]["multiplicities"]
    near_integer = max(abs(v - round(v)) for v in mult.values())
    rounded = {k: round(v) for k, v in mult.items() if round(v) != 0}
    mu_ratio = [x / m["mu"][0] for x in m["mu"]]
    near_cutoff = [x for x in mu_ratio if 1e-4 < x < 1e-2]
    rows = [
        ("accuracy at 200 steps", m["robustness"]["accuracy_at_200_steps"], m["robustness"]["accuracy_at_200_steps"] > 0.999, "> 0.999"),
        ("median defect", m["delta"]["median"], m["delta"]["median"] < 0.05, "< 0.05"),
        ("r", m["r"], m["r"] in (3, 5), "3 or 5"),
        ("mu near the cutoff", len(near_cutoff), not near_cutoff, "none"),
        ("character multiplicities, distance from integers", near_integer, near_integer < 0.05, "< 0.05"),
        ("representation", rounded, rounded in ({"rho3": 1}, {"rho3": 1, "two": 1}), "rho3 or two + rho3"),
        ("some metric compatible (residual)", hol["some_metric_residual"], hol["some_metric_residual"] < 0.05, "< 0.05"),
        ("Fisher metric compatible (median loop orthogonality error)", hol["fisher_orthogonality_error_median"],
         hol["fisher_orthogonality_error_median"] < 0.05, "< 0.05"),
    ]
    return [{"criterion": n, "value": v, "pass": bool(ok), "required": need} for n, v, ok, need in rows]


def main():
    global OUT, CKPT
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()
    if args.steps != 3000:
        OUT, CKPT = ROOT / "results" / f"m2_{args.steps}steps", ROOT / "checkpoints" / f"m2_{args.steps}steps"
    runner.run_all(jobs(args.steps), workers=5)
    floor = train.optimal_loss(0.1)
    summary, passed = {"seeds": {}}, True
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for s in SEEDS:
        m = json.loads((OUT / f"seed{s}.json").read_text())
        rows = judge(m)
        summary["seeds"][str(s)] = rows
        passed &= all(r["pass"] for r in rows)
        log = [r for r in m["logs"]["base"] if r["probe_loss"] - floor > 0]
        ax.loglog([r["probe_loss"] - floor for r in log], [r["probe_delta_median"] for r in log], ".", ms=4,
                  label=f"seed {s}")
        print(f"seed {s}: " + "; ".join(f"{'PASS' if r['pass'] else 'FAIL'} {r['criterion']}={r['value'] if not isinstance(r['value'], float) else format(r['value'], '.3g')}" for r in rows))
    ax.set_xlabel("excess loss over the label-smoothing floor (nats)")
    ax.set_ylabel("median isometry defect δ")
    ax.set_title(f"Orthogonal organism, {args.steps} training steps", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "delta_vs_excess_loss.png", dpi=150)
    summary["passed"] = passed
    summary["steps"] = args.steps
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("M2", "PASSED" if passed else "FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
