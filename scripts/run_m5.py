"""Milestone 5: the payoff test. Transported against fixed steering vectors on four groups of models.

    uv run python scripts/run_m5.py

Needs the M2 (6,000-step) and M3 checkpoints. Writes results/m5/{group}_seed{n}.json,
results/m5/steering.png and results/m5/verdict.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ctxtransport import steering, train
from ctxtransport.evaluate import evaluate_model

ROOT = Path(__file__).resolve().parents[1]
OUT, CKPT, M3 = ROOT / "results" / "m5", ROOT / "checkpoints", ROOT / "results" / "m3"
SEEDS = range(5)
LAMS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
#: Walk steps that stay inside the training length: 12 tokens of burn-in + 12 = 24.
WITHIN = 12


def lowest_delta_lam(arm: str, long_horizon: bool = False) -> float:
    """The penalty strength whose median-over-seeds defect is lowest, among those that still solve the task.

    With long_horizon, 'solve' also means every seed is above 99% accuracy at 200 steps.
    """
    best = None
    for lam in LAMS:
        runs = [json.loads((M3 / f"{arm}_lam{lam:g}_seed{s}.json").read_text()) for s in SEEDS]
        if min(r["accuracy"] for r in runs) <= 0.99:
            continue
        if long_horizon and min(r["robustness"]["accuracy_at_200_steps"] for r in runs) <= 0.99:
            continue
        med = float(np.median([r["delta"]["median"] for r in runs]))
        if best is None or med < best[1]:
            best = (lam, med)
    return best[0]


def groups() -> dict:
    free, capped, stable = lowest_delta_lam("free"), lowest_delta_lam("capped"), lowest_delta_lam("free", True)
    return {
        "orthogonal": {"label": "orthogonal (M2, 6,000 steps)", "ckpt": lambda s: CKPT / "m2_6000steps" / f"seed{s}.pt"},
        "tanh_lam0": {"label": "tanh, no penalty", "ckpt": lambda s: CKPT / "m3" / f"free_lam0_seed{s}.pt"},
        "tanh_low_free": {"label": f"tanh, lowest δ, free readout (λ = {free:g})",
                          "ckpt": lambda s: CKPT / "m3" / f"free_lam{free:g}_seed{s}.pt"},
        "tanh_low_capped": {"label": f"tanh, lowest δ, capped readout (λ = {capped:g})",
                            "ckpt": lambda s: CKPT / "m3" / f"capped_lam{capped:g}_seed{s}.pt"},
        "tanh_low_stable": {"label": f"tanh, lowest δ with every seed accurate at 200 steps (free, λ = {stable:g})",
                            "ckpt": lambda s: CKPT / "m3" / f"free_lam{stable:g}_seed{s}.pt"},
    }


def measure(path: Path) -> dict:
    model, cfg, _ = train.load(path)
    task = train.make_task(cfg.task)
    summary, raw = evaluate_model(model, task, max_loop_len=0)
    basis = raw["subspace"].basis
    run = steering.steering_run(model, task, basis)
    out = {
        "checkpoint": str(path.relative_to(ROOT)), "delta_median": summary["delta"]["median"], "r": summary["r"],
        "accuracy": summary["accuracy"], "quadratic_ratio": run["quadratic_ratio"],
        "slope_transported": steering.slope(run["quad_transported"]),
        "slope_fixed": steering.slope(run["quad_fixed"]),
        # A directly computed KL is round-off below about 1e-12, so the large-vector slope stops there.
        "slope_transported_large_eps": steering.slope_above(run["kl_large_transported"], math.log(1e-12)),
        "slope_predicted_from_q": steering.predicted_slope(raw["steps"]["q_eigs"]),
        # Diagnostics added after the first M5 run (not part of the frozen criteria).
        "slope_transported_first_12": steering.slope(run["quad_transported"], stop=WITHIN + 1),
        "slope_projected": steering.slope(run["quad_projected"]),
        "cos_transported_first_12": float(np.mean(run["cos_transported"][1:WITHIN + 1])),
        "accuracy_at_walk_step": {str(t): run["accuracy"][t] for t in (0, WITHIN, 25, 50)},
        "quadratic_ratio_at_a_tenth": run["quadratic_ratio_at_a_tenth"],
        # Two frames (added 9 Dec): does each vector push toward where it was first aimed, or where the painted arrow is now?
        "target_share_fixed": float(np.mean(run["target_share_fixed"][1:])),
        "target_share_fixed_min": float(np.min(run["target_share_fixed"][1:])),
        "arrow_share_fixed": float(np.mean(run["arrow_share_fixed"][1:])),
        "arrow_share_transported": float(np.mean(run["arrow_share_transported"][1:])),
        "target_share_transported": float(np.mean(run["target_share_transported"][1:])),
        "lab_cos_fixed": float(np.mean(run["lab_cos_fixed"][1:])),
        "lab_cos_transported": float(np.mean(run["lab_cos_transported"][1:])),
        "cos_transported": float(np.mean(run["cos_transported"][1:])),
        "cos_fixed": float(np.mean(run["cos_fixed"][1:])),
        "fixed_kl_range_factor": math.exp(max(run["quad_fixed"]) - min(run["quad_fixed"])),
        "two_paths": steering.two_paths(model, task, basis, raw["fbar"], raw["min_between"]),
        "curves": run,
    }
    for key in ("slope_transported", "slope_predicted_from_q"):
        out[key.replace("slope", "half_life")] = math.log(2) / -out[key] if out[key] < -0.01 else None
    return out


def figure(results: dict, labels: dict):
    fig, axes = plt.subplots(2, len(results), figsize=(3.8 * len(results), 6.5), sharex=True)
    for col, (name, runs) in enumerate(results.items()):
        for line, (prefix, title) in enumerate((("kl_small", "small vector (KL ≈ 1e-4 at the base state)"),
                                                ("kl_large", "large vector (KL = 0.3 nat at the base state)"))):
            ax = axes[line, col]
            for i, r in enumerate(runs):
                c = r["curves"]
                if prefix == "kl_small":  # the quadratic form does not hit float round-off
                    tr = np.array(c["quad_transported"]) + math.log(steering.EPS_SMALL ** 2)
                    fx = np.array(c["quad_fixed"]) + math.log(steering.EPS_SMALL ** 2)
                else:  # the KL itself; below about 1e-16 it is float round-off
                    tr = np.maximum(np.array(c["kl_large_transported"]), math.log(1e-16))
                    fx = np.maximum(np.array(c["kl_large_fixed"]), math.log(1e-16))
                ax.plot(tr / math.log(10), color="C0", lw=1, label="transported" if i == 0 else None)
                ax.plot(fx / math.log(10), color="C1", lw=1, ls="--", label="fixed" if i == 0 else None)
            if line == 0:
                ax.set_title(labels[name].replace(" (", "\n("), fontsize=8)
            else:
                ax.set_xlabel("tokens since the vector was fitted")
            if col == 0:
                ax.set_ylabel(f"mean log₁₀ KL\n{title}", fontsize=8)
            if line == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Steering effect along a trajectory: transported by the model's Jacobians, or the same vector everywhere")
    fig.savefig(OUT / "steering.png", dpi=150, bbox_inches="tight")


def verdict(results: dict, labels: dict) -> dict:
    ok = {}
    every = [r for runs in results.values() for r in runs]
    ok["quadratic regime (KL(2ε)/KL(ε) within 3.8–4.2, every model)"] = all(3.8 < r["quadratic_ratio"] < 4.2 for r in every)
    ok["orthogonal models flat (|slope| < 0.02)"] = all(abs(r["slope_transported"]) < 0.02 for r in results["orthogonal"])
    for name in results:
        ok[f"slope within 0.02 of the slope Q predicts — {labels[name]}"] = all(
            abs(r["slope_transported"] - r["slope_predicted_from_q"]) < 0.02 for r in results[name])
    ok["no-penalty models decay (slope < −0.05)"] = all(r["slope_transported"] < -0.05 for r in results["tanh_lam0"])
    for name in results:
        ok[f"transported effect is the rotated original (cosine > 0.95) and fixed is lower — {labels[name]}"] = all(
            r["cos_transported"] > 0.95 and r["cos_fixed"] < r["cos_transported"] for r in results[name])
    defined = [r for r in every if r["half_life_transported"] and r["half_life_predicted_from_q"]]
    ok[f"half-life within a factor 2 of the prediction, where both are defined ({len(defined)} of {len(every)} models)"] = all(
        0.5 < r["half_life_transported"] / r["half_life_predicted_from_q"] < 2 for r in defined)
    worst_low = min(r["slope_transported"] for r in results["tanh_low_free"])
    best_zero = max(r["slope_transported"] for r in results["tanh_lam0"])
    ok["slope separates the low-δ free models from the no-penalty models"] = worst_low > best_zero

    lines = ["# M5 verdict", "",
             "Slopes are per token, of mean log KL of the transported vector, fitted over 50 tokens. The small-vector slope uses "
             "the quadratic form ½uᵀFu, which is exact in the limit of a small vector; the large-vector slope uses the KL itself "
             "(0.3 nat at the base state) and is fitted only while that KL is above 1e-12.", "",
             "\"Slope Q predicts\" is the mean one-step change in log KL for a randomly oriented vector in D. It is biased "
             "toward steeper decay, because a transported vector turns toward the slowest-decaying directions; in the no-penalty "
             "models, where nothing else interferes, the measured slope is less steep than it by 0.06 to 0.31.", "",
             "| models | seed | median δ | slope, transported | slope Q predicts | slope, large vector | slope, fixed | cosine, transported | cosine, fixed | half-life (tokens) | predicted half-life |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda x: "—" if x is None else f"{x:.1f}"
    for name, runs in results.items():
        for s, r in zip(SEEDS, runs):
            lines.append(f"| {labels[name]} | {s} | {r['delta_median']:.4f} | {r['slope_transported']:+.4f} | "
                         f"{r['slope_predicted_from_q']:+.4f} | {r['slope_transported_large_eps']:+.4f} | {r['slope_fixed']:+.4f} | "
                         f"{r['cos_transported']:.3f} | {r['cos_fixed']:.3f} | {fmt(r['half_life_transported'])} | "
                         f"{fmt(r['half_life_predicted_from_q'])} |")
    lines += ["", "## Predictions", ""] + [f"- **{'Holds' if v else 'Fails'}**: {k}" for k, v in ok.items()]

    as_expected = lambda r: all(v["pushes_toward"] == v["expected"] for v in r["two_paths"].values())
    exceptions = [f"{labels[name]}, seed {s}" for name, runs in results.items() for s, r in zip(SEEDS, runs) if not as_expected(r)]
    lines += ["", "## Two frames: the output first aimed at, and the arrow painted on the cube", "",
              "The vector is fitted toward +x. Picture an arrow painted on the marked face pointing at +x; it turns with the cube. "
              "Shares are of (walk, step) pairs over 256 walks of 50 tokens: how often the output that gains most is +x, and how often "
              "it is the output the arrow points to now. Cosines are of the change in output probabilities with the original change, "
              "unturned (lab frame) or turned with the cube (the 'cosine, transported / fixed' columns above).", "",
              "| models | seed | unchanged: share toward +x | unchanged: lowest share at any step | unchanged: share toward the arrow | carried: share toward the arrow | carried: share toward +x | lab-frame cosine, unchanged | lab-frame cosine, carried |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, runs in results.items():
        for s, r in zip(SEEDS, runs):
            lines.append(f"| {labels[name]} | {s} | {r['target_share_fixed']:.3f} | {r['target_share_fixed_min']:.3f} | {r['arrow_share_fixed']:.3f} | "
                         f"{r['arrow_share_transported']:.3f} | {r['target_share_transported']:.3f} | {r['lab_cos_fixed']:.3f} | {r['lab_cos_transported']:.3f} |")
    lines += ["", "## Four paths to the same state", "",
              "One vector fitted at +z toward +x, carried round four loops that return to +z. Medians over 64 base states. "
              f"In {len(every) - len(exceptions)} of {len(every)} models all four loops push toward the expected output"
              + (f"; the exceptions: {'; '.join(exceptions)}." if exceptions else "."), "",
              "| models | seed | loop | KL / original | pushes toward | expected | share pushing as expected | return gap, visible part / between-state distance | return gap, all coordinates / norm of state |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, runs in results.items():
        r = runs[0]
        for loop, v in r["two_paths"].items():
            lines.append(f"| {labels[name]} | 0 | {loop} | {v['kl_ratio_to_original']:.3f} | {v['pushes_toward']} | {v['expected']} | "
                         f"{v['share_pushing_toward_expected']:.2f} | {v['return_gap_over_between_state_distance']:.3f} | "
                         f"{v['return_gap_all_coordinates_over_norm']:.3f} |")
    lines += ["", "## Diagnostics (added after the first run; not part of the frozen criteria)", "",
              "Models were trained and Q was measured on sequences of 24 tokens. The walk here is 12 tokens of burn-in plus 50, so "
              "only its first 12 steps lie inside the training length. \"Projected\" transport drops, after every step, the part of "
              "the vector the readout cannot see.", "",
              "| models | seed | slope Q predicts | slope, first 12 steps | slope, all 50 steps | slope, projected, all 50 | cosine, first 12 steps | accuracy at walk step 12 / 25 / 50 | KL(2ε)/KL(ε) at ε | at ε/10 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, runs in results.items():
        for s, r in zip(SEEDS, runs):
            a = r["accuracy_at_walk_step"]
            lines.append(f"| {labels[name]} | {s} | {r['slope_predicted_from_q']:+.4f} | {r['slope_transported_first_12']:+.4f} | "
                         f"{r['slope_transported']:+.4f} | {r['slope_projected']:+.4f} | {r['cos_transported_first_12']:.3f} | "
                         f"{a['12']:.2f} / {a['25']:.2f} / {a['50']:.2f} | {r['quadratic_ratio']:.3f} | {r['quadratic_ratio_at_a_tenth']:.3f} |")
    (OUT / "verdict.md").write_text("\n".join(lines) + "\n")
    return ok


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    spec = groups()
    labels = {name: g["label"] for name, g in spec.items()}
    results = {}
    for name, g in spec.items():
        results[name] = []
        for s in SEEDS:
            out = OUT / f"{name}_seed{s}.json"
            if not out.exists():
                out.write_text(json.dumps(measure(g["ckpt"](s)), indent=1))
            results[name].append(json.loads(out.read_text()))
            r = results[name][-1]
            print(f"{name} seed {s}: delta {r['delta_median']:.4f} slope {r['slope_transported']:+.4f} "
                  f"predicted {r['slope_predicted_from_q']:+.4f} cos {r['cos_transported']:.3f}/{r['cos_fixed']:.3f}", flush=True)
    figure(results, labels)
    ok = verdict(results, labels)
    (OUT / "summary.json").write_text(json.dumps({"predictions": ok, "labels": labels}, indent=1))
    for k, v in ok.items():
        print(f"{'HOLDS' if v else 'FAILS'}  {k}")


if __name__ == "__main__":
    main()
