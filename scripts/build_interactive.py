"""Build the interactive figures and the essay that embeds them: self-contained HTML files that run the real models.

    uv run python scripts/build_interactive.py

Needs the checkpoints from run_m2.py --steps 6000 and run_m3.py. Writes
  interactive/data/*.json      exported weights, the 80 sweep runs, the M2 training curves, and reference
                               values that scripts/check_interactive.mjs compares with the JavaScript
  interactive/index.html       the essay (blog/post.md) with all four figures in place
  interactive/{carry,loops,runs,plateau,step}.html   each figure on its own
"""

from __future__ import annotations

import json
import re
from html import escape as html_escape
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

    floor = train.optimal_loss(0.1)
    points = [{"seed": seed, "step": row["step"], "excess": row["probe_loss"] - floor, "delta": row["probe_delta_median"],
               "r": row["probe_r"]}
              for seed, m in enumerate(orth) for row in m["logs"]["base"]
              # Step 0 is the untrained network: its defect (6 to 33) is off the scale and its test subspace means nothing yet.
              if row["probe_loss"] - floor > 0 and row["step"] > 0]
    ratios = sorted(p["delta"] / p["excess"] ** 0.5 for p in points if p["r"] == 5 and p["excess"] < 1e-3)
    plateau = {"points": points, "ratio": ratios[len(ratios) // 2]}
    (OUT / "data" / "training.json").write_text(json.dumps(plateau, separators=(",", ":")))
    print(f"training curve: {len(points)} points, median delta / sqrt(excess) = {plateau['ratio']:.2f}")

    data = {**payload, **runs_payload, "plateau": plateau}
    parts = {"/*__CSS__*/": (SRC / "widgets.css").read_text(), "/*__CORE__*/": (SRC / "core.js").read_text(),
             "/*__WIDGETS__*/": (SRC / "widgets.js").read_text()}

    def assemble(template: str, fields: dict, page_data: dict) -> str:
        html = (SRC / template).read_text()
        for key, value in {**fields, **parts}.items():
            html = html.replace(key, value)
        return html.replace("/*__DATA__*/", json.dumps(page_data, separators=(",", ":")))

    pages = {
        "carry": ("Carry a steering vector, or keep it fixed", "mountSteering", '{ mode: "carry" }', payload),
        "loops": ("Four ways home, four different vectors", "mountSteering", '{ mode: "loops" }', payload),
        "runs": ("All 80 training runs of the tanh network", "mountRuns", "{}", runs_payload),
        "plateau": ("Defect against how exact the fit is", "mountPlateau", "{}", {"plateau": plateau}),
        "step": ("One step inside the network", "mountStep", "{}", payload),
    }
    for name, (title, mount, opts, page_data) in pages.items():
        html = assemble("page.html", {"__TITLE__": title, "__MOUNT__": mount, "__OPTS__": opts}, page_data)
        (OUT / f"{name}.html").write_text(html)
        print(f"interactive/{name}.html  {len(html) / 1024:.0f} KiB")

    source = (ROOT / "blog" / "post.md").read_text()
    minutes = reading_minutes(source)
    source, found = re.subn(r"\d+-minute read", f"{minutes}-minute read", source)
    print(f"reading time: {minutes} minutes" + ("" if found else " (no 'N-minute read' in the post to update)"))
    title, body = render_post(source)
    html = assemble("essay.html", {"__TITLE__": title, "__BODY__": body}, data)
    (OUT / "index.html").write_text(html)
    print(f"interactive/index.html  {len(html) / 1024:.0f} KiB")


# ---------------------------------------------------------------- blog/post.md -> HTML

def reading_minutes(source: str, words_per_minute: int = 240) -> int:
    """Reading time of the post's visible text: figure markers, link addresses and table rules are not words."""
    text = re.sub(r"\{\{\w+\}\}", " ", source)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    lines = [line for line in text.split("\n") if not re.fullmatch(r"[|\-\s:]+", line)]
    words = re.sub(r"[|*#>`]", " ", "\n".join(lines)).split()
    return round(len(words) / words_per_minute)


def _inline(text: str) -> str:
    text = html_escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)


def render_post(source: str):
    """The small subset of Markdown the post uses: headings, paragraphs, lists, pipe tables, '> ' notes, and {{figure}} markers.

    The first three paragraphs are the kicker (before the title), the standfirst and the byline.
    """
    blocks = [b.strip() for b in re.split(r"\n\s*\n", source.strip()) if b.strip()]
    out, title, lead = [], "", ["standfirst", "byline"]
    for block in blocks:
        lines = block.split("\n")
        if (m := re.fullmatch(r"\{\{(\w+)\}\}", block)):
            out.append(f'<figure><div data-figure="{m.group(1)}"></div></figure>')
        elif block.startswith("# "):
            title = block[2:].strip()
            out.append(f"<h1>{_inline(title)}</h1>")
        elif block.startswith("> "):
            out.append(f'<p class="aside">{_inline(" ".join(line.lstrip("> ") for line in lines))}</p>')
        elif block.startswith("## "):
            out.append(f"<h2>{_inline(block[3:].strip())}</h2>")
        elif all(line.startswith("|") for line in lines):
            rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines if not re.fullmatch(r"[|\-\s:]+", line)]
            head = "".join(f"<th>{_inline(c)}</th>" for c in rows[0])
            body = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in row) + "</tr>" for row in rows[1:])
            out.append(f'<div class="wide"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')
        elif all(re.match(r"\d+\. ", line) for line in lines):
            out.append("<ol>" + "".join(f"<li>{_inline(re.sub(r'^\d+\. ', '', line))}</li>" for line in lines) + "</ol>")
        elif all(line.startswith("- ") for line in lines):
            out.append("<ul>" + "".join(f"<li>{_inline(line[2:])}</li>" for line in lines) + "</ul>")
        else:
            cls = ' class="kicker"' if not title else f' class="{lead.pop(0)}"' if lead else ""
            out.append(f"<p{cls}>{_inline(' '.join(lines))}</p>")
    return title, "\n".join(out)


if __name__ == "__main__":
    main()
