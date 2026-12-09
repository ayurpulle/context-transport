"""Audit: how much do the transitions out of the start state move the reported median defect?

One visited transition in 24 starts from the learned start state h0, so the same six
(h0, token) pairs repeat many times in the sample the median is taken over.

    uv run python scripts/audit_start_state.py

Writes results/audit/start_state.json: per checkpoint, the median defect over all visited
transitions (the reported number) and over those that do not start from h0.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ctxtransport import train
from ctxtransport.evaluate import evaluate_model

ROOT = Path(__file__).resolve().parents[1]
LENGTH = 24


def main():
    torch.set_num_threads(4)
    rows = {}
    for path in sorted((ROOT / "checkpoints").glob("m*/*.pt")):
        if path.name.startswith("base_"):
            continue
        model, cfg, _ = train.load(path)
        _, raw = evaluate_model(model, train.make_task(cfg.task), length=LENGTH, max_loop_len=0)
        delta = raw["steps"]["delta"]
        from_start = torch.arange(delta.numel()) % LENGTH == 0
        rows[str(path.relative_to(ROOT / "checkpoints"))] = {
            "median_all": float(delta.median()), "median_without_start": float(delta[~from_start].median())}
    change = [abs(r["median_without_start"] - r["median_all"]) / r["median_all"] for r in rows.values()]
    out = {"largest_relative_change": max(change), "checkpoints": rows}
    (ROOT / "results" / "audit").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "audit" / "start_state.json").write_text(json.dumps(out, indent=1))
    worst = max(rows, key=lambda k: abs(rows[k]["median_without_start"] - rows[k]["median_all"]) / rows[k]["median_all"])
    print(f"{len(rows)} checkpoints; largest relative change {max(change):.3%} at {worst}: {rows[worst]}")
    for key in ("m3/free_lam10_seed2.pt", "m3/capped_lam10_seed1.pt", "m3/free_lam1_seed0.pt", "m2/seed1.pt"):
        print(key, rows[key])


if __name__ == "__main__":
    main()
