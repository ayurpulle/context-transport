"""Build the interactive figures in interactive/: self-contained HTML files that run the real models in the browser.

    uv run python scripts/build_interactive.py

Needs the checkpoints from run_m2.py --steps 6000 and run_m3.py. Writes
  interactive/data/models.json     weights of four organisms and the basis of their test subspace
  interactive/data/reference.json  values computed here, which scripts/check_interactive.mjs compares with the JavaScript
  interactive/data/runs.json       the 80 runs of the M3 sweep
  interactive/carry.html, loops.html, runs.html   the figures, with script and data inlined
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ctxtransport import geometry, steering, tasks, train
from ctxtransport.evaluate import evaluate_model
from ctxtransport.organisms import HandBuilt

ROOT = Path(__file__).resolve().parents[1]
OUT, SRC = ROOT / "interactive", ROOT / "interactive" / "src"
TASK = tasks.cube_task()

MODELS = [
    ("handbuilt", "Hand-built", "Three numbers and one rotation matrix per token. Exact by construction.", None),
    ("orthogonal", "Rotations, trained", "32 units; every token's transition is constrained to be a rotation.",
     "checkpoints/m2_6000steps/seed0.pt"),
    ("tanh", "Tanh, trained", "32 units, unconstrained, no penalty.", "checkpoints/m3/free_lam0_seed0.pt"),
    ("tanh_penalty", "Tanh + penalty", "The same network after training with the strongest defect penalty.",
     "checkpoints/m3/free_lam10_seed0.pt"),
]


def rounded(t: torch.Tensor):
    return [float(f"{x:.9g}") for x in t.flatten().tolist()]


def export(key, label, blurb, ckpt):
    if ckpt is None:
        model = HandBuilt.cube(2.0)
        bias, out_bias = None, torch.zeros(6)
    else:
        model, _, _ = train.load(ROOT / ckpt)
        bias = model.bias.detach() if hasattr(model, "bias") else None
        out_bias = model.out.bias.detach()
    summary, raw = evaluate_model(model, TASK, max_loop_len=0)
    with torch.no_grad():
        weights = model.transitions().detach()
        basis = raw["subspace"].basis
        entry = {
            "key": key, "label": label, "blurb": blurb, "d": model.d, "r": summary["r"],
            "tanh": bias is not None, "defect": summary["delta"]["median"],
            "w": rounded(weights), "b": rounded(bias) if bias is not None else None,
            "out_w": rounded(model.readout_weight.detach()), "out_b": rounded(out_bias),
            "h0": rounded(model.initial_state(1)[0].detach()), "basis": rounded(basis),
        }
        reference = walk_reference(model, basis)
    return entry, reference


@torch.no_grad()
def walk_reference(model, basis, n_tokens: int = 40, seed: int = 0, target: int = 0):
    """Fit a vector at the start state toward +x, then follow one fixed token sequence. Same numbers the page shows."""
    tokens = torch.randint(0, 6, (n_tokens,), generator=torch.Generator().manual_seed(seed))
    with model.cached():
        h = model.initial_state(1)
        weight = model.readout_weight
        v = steering._steering_vector(model, basis, h, target)
        u = v.clone()
        rows = []
        for t in range(n_tokens + 1):
            f = geometry.fisher(weight, model.logits(h))
            cov = geometry.output_cov(model.logits(h))
            rows.append({
                "p": torch.softmax(model.logits(h), -1)[0].tolist(),
                "strength_carried": float(2 * steering._quad(f, u)),
                "strength_unchanged": float(2 * steering._quad(f, v)),
                "dp_carried": torch.einsum("nab,bi,ni->na", cov, weight, u)[0].tolist(),
                "dp_unchanged": torch.einsum("nab,bi,ni->na", cov, weight, v)[0].tolist(),
            })
            if t < n_tokens:
                tok = tokens[t:t + 1]
                h = model.step(h, tok)
                u = model.transport(h, tok, u.unsqueeze(-1)).squeeze(-1)
    return {"tokens": tokens.tolist(), "rows": rows}


def main():
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    models, reference = [], {}
    for spec in MODELS:
        entry, ref = export(*spec)
        models.append(entry)
        reference[entry["key"]] = ref
        print(f"{entry['key']}: d {entry['d']} r {entry['r']} defect {entry['defect']:.3g}")
    task = {"table": TASK.table.tolist(), "generators": tasks.GENERATORS.tolist(), "normals": tasks.NORMALS.tolist(),
            "start": TASK.start, "names": ["+x", "-x", "+y", "-y", "+z", "-z"]}
    payload = {"task": task, "models": models}
    (OUT / "data" / "models.json").write_text(json.dumps(payload, separators=(",", ":")))
    (OUT / "data" / "reference.json").write_text(json.dumps(reference, separators=(",", ":")))

    rows = json.loads((ROOT / "results" / "m3" / "summary.json").read_text())["rows"]
    keep = ("arm", "lam", "seed", "accuracy", "accuracy_at_200_steps", "delta", "sigma50", "sigma50_status",
            "tanh_slope_mean", "readout_norm", "fisher_orthogonality")
    runs = [{k: r[k] for k in keep} for r in rows]
    orth = [json.loads((ROOT / "results" / "m2_6000steps" / f"seed{s}.json").read_text()) for s in range(5)]
    runs_payload = {"runs": runs, "orthogonal": {
        "sigma50": [min(m["robustness"]["sigma50"] for m in orth), max(m["robustness"]["sigma50"] for m in orth)],
        "delta": [min(m["delta"]["median"] for m in orth), max(m["delta"]["median"] for m in orth)]}}
    (OUT / "data" / "runs.json").write_text(json.dumps(runs_payload, separators=(",", ":")))

    core = (SRC / "core.js").read_text()
    for name, template, data in (("carry", "carry.html", payload), ("loops", "carry.html", payload),
                                 ("runs", "runs.html", runs_payload)):
        html = (SRC / template).read_text()
        html = html.replace("/*__CORE__*/", core).replace("/*__DATA__*/", json.dumps(data, separators=(",", ":")))
        html = html.replace("__MODE__", name)
        (OUT / f"{name}.html").write_text(html)
        print(f"interactive/{name}.html  {len(html) / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
