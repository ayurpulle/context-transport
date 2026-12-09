"""Milestone 4: the negative control. The tanh organism on the reset monoid, no penalty, five seeds.

    uv run python scripts/run_m4.py

Writes results/m4/seed{n}.json and results/m4/summary.json. Finished seeds are skipped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ctxtransport import runner

ROOT = Path(__file__).resolve().parents[1]
OUT, CKPT = ROOT / "results" / "m4", ROOT / "checkpoints" / "m4"
SEEDS = range(5)


def jobs():
    return [{"out": str(OUT / f"seed{s}.json"), "ckpt": str(CKPT / f"seed{s}.pt"),
             "base_ckpt": str(CKPT / f"base_seed{s}.pt"),
             "config": {"kind": "tanh", "task": "reset", "seed": s, "lam": 0.0}, "penalty_stage": True}
            for s in SEEDS]


def main():
    runner.run_all(jobs())
    summary, passed = {"seeds": {}}, True
    for s in SEEDS:
        m = json.loads((OUT / f"seed{s}.json").read_text())
        row = {
            "accuracy": m["accuracy"],
            "accuracy_at_200_steps": m["robustness"]["accuracy_at_200_steps"],
            "r": m["r"],
            "delta_reset_tokens_median": m["delta_reset_tokens"]["median"],
            "delta_reset_tokens_min": m["delta_reset_tokens"]["min"],
            "delta_keep_token_median": m["delta_keep_token"]["median"],
            "largest_q_eigenvalue_median": m["q_eig_max"]["median"],
            "sigma50": m["robustness"]["sigma50"],
            "sigma50_status": m["robustness"]["sigma50_status"],
        }
        row["pass"] = bool(row["accuracy"] > 0.99 and row["delta_reset_tokens_median"] > 0.9)
        passed &= row["pass"]
        summary["seeds"][str(s)] = row
        print(f"seed {s}: {'PASS' if row['pass'] else 'FAIL'} " + " ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k != "pass"))
    summary["required"] = "accuracy > 0.99 and median defect on reset tokens > 0.9, every seed"
    summary["passed"] = passed
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("M4", "PASSED" if passed else "FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
