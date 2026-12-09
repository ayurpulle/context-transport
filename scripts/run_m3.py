"""Milestone 3: the free tanh organism across a penalty sweep, with and without a cap on the readout norm.

    uv run python scripts/run_m3.py --smoke    # one seed: lam 0 and 0.1, then a long lam = 1 run that fixes the schedule
    uv run python scripts/run_m3.py            # 8 penalty strengths x 5 seeds x 2 arms = 80 runs

Writes results/m3/{free,capped}_lam{...}_seed{n}.json, results/m3/cost.png and results/m3/verdict.md.
Finished runs are skipped, so the script can be re-run after an interruption.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.stats import spearmanr

from ctxtransport import runner

ROOT = Path(__file__).resolve().parents[1]
OUT, CKPT = ROOT / "results" / "m3", ROOT / "checkpoints" / "m3"
LAMS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
SEEDS = range(5)
ARMS = ("free", "capped")
SHORT = {"penalty_steps": 3000, "penalty_lr": 1e-3, "penalty_lr_final": 1e-3}
LONG = {"penalty_steps": 10000, "penalty_lr": 1e-3, "penalty_lr_final": 1e-4}
SIGMA_ABOVE = 0.8  # value given to runs that never fall under 50% on the noise grid, for ranking only


def job(arm: str, lam: float, seed: int, schedule: dict, out_dir: Path = OUT, tag: str = "") -> dict:
    name = f"{arm}_lam{lam:g}_seed{seed}{tag}"
    return {"out": str(out_dir / f"{name}.json"), "ckpt": str(CKPT / f"{name}.pt"),
            "base_ckpt": str(CKPT / f"base_seed{seed}.pt"),
            "config": {"kind": "tanh", "task": "cube", "seed": seed, "lam": lam, "cap_readout": arm == "capped",
                       **schedule},
            "penalty_stage": True}


def row(m: dict) -> dict:
    hol = m["holonomy"]["4"]
    rob = m["robustness"]
    return {
        "arm": "capped" if m["config"]["cap_readout"] else "free", "lam": m["config"]["lam"], "seed": m["config"]["seed"],
        "accuracy": m["accuracy"], "accuracy_at_200_steps": rob["accuracy_at_200_steps"], "r": m["r"],
        "delta": m["delta"]["median"], "q_eig_max": m["q_eig_max"]["median"], "q_eig_min": m["q_eig_min"]["median"],
        "sigma50": rob["sigma50"], "sigma50_status": rob["sigma50_status"],
        "loops_used": hol["n_used"], "loops": hol["n_loops"],
        "loop_moduli_min": hol.get("loop_moduli_min"), "loop_moduli_max": hol.get("loop_moduli_max"),
        "some_metric_residual": hol.get("some_metric_residual"),
        "fisher_orthogonality": hol.get("fisher_orthogonality_error_median"),
        "tanh_slope_mean": m["amplitude"]["tanh_slope_mean"], "readout_norm": m["amplitude"]["readout_norm"],
        "centroid_radius": m["amplitude"]["centroid_radius"], "within_over_between": m["within_over_between"],
    }


def is_isometric(r: dict) -> bool:
    """The frozen free-arm criterion for one run: delta, accuracy, loop moduli, loop orthogonality."""
    return bool(
        r["delta"] < 0.05 and r["accuracy"] > 0.99 and r["loops_used"] > 0
        and abs(r["loop_moduli_min"] - 1) < 0.05 and abs(r["loop_moduli_max"] - 1) < 0.05
        and r["fisher_orthogonality"] < 0.05)


HEADER = ("| λ | seeds passing | median δ | lowest δ | Q eigenvalues, smallest–largest | loop orthogonality error | "
          "accuracy at 200 steps | σ₅₀ (mean) | mean tanh′ | readout norm |")


def sigma_rank(r: dict) -> float:
    return SIGMA_ABOVE if r["sigma50_status"] == "above" else r["sigma50"]


def smoke():
    out = OUT / "smoke"
    jobs = [job("free", 0.0, 0, SHORT, out), job("free", 0.1, 0, SHORT, out), job("free", 1.0, 0, LONG, out, "_long")]
    runner.run_all(jobs, workers=3)
    rows = [row(json.loads(Path(j["out"]).read_text())) for j in jobs]
    for j, r in zip(jobs, rows):
        log = json.loads(Path(j["out"]).read_text())["logs"]["penalty"]
        print(f"{Path(j['out']).stem}: delta {r['delta']:.4f} acc {r['accuracy']:.3f} acc@200 {r['accuracy_at_200_steps']:.3f} "
              f"tanh' {r['tanh_slope_mean']:.2f} |W| {r['readout_norm']:.2f}  penalty {log[0]['penalty']:.4f} -> {log[-1]['penalty']:.5f}")
    long_ok = rows[2]["delta"] < 0.05
    schedule = {"name": "long" if long_ok else "short", **(LONG if long_ok else SHORT),
                "reason": f"smoke run at lam = 1 with 10,000 penalty steps and decayed learning rate reached median delta "
                          f"{rows[2]['delta']:.4f}; the sweep uses that schedule only if this is under 0.05"}
    (OUT / "schedule.json").write_text(json.dumps(schedule, indent=1))
    print("sweep schedule:", schedule["name"])


def figure(rows):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for col, arm in enumerate(ARMS):
        sub = [r for r in rows if r["arm"] == arm]
        lam = np.array([r["lam"] for r in sub])
        colour = np.log10(np.where(lam > 0, lam, 0.003))
        for line, (key, label) in enumerate((("sigma", "σ₅₀: noise that halves accuracy at 200 steps"),
                                            ("accuracy_at_200_steps", "accuracy at 200 steps, no noise"))):
            ax = axes[line, col]
            y = [sigma_rank(r) if key == "sigma" else r[key] for r in sub]
            sc = ax.scatter([r["delta"] for r in sub], y, c=colour, cmap="viridis", s=22)
            ax.set_xscale("log")
            ax.set_xlim(0.04, 1.2)
            ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0], labels=["0.05", "0.1", "0.2", "0.5", "1"])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if col == 0:
                ax.set_ylabel(label, fontsize=9)
            if line == 0:
                ax.set_title(f"{arm} readout")
                if any(r["sigma50_status"] == "above" for r in sub):
                    ax.axhline(SIGMA_ABOVE, color="grey", lw=0.5, ls=":")
            else:
                ax.set_xlabel("median isometry defect δ (dashed line: the 0.05 threshold)")
            ax.axvline(0.05, color="grey", lw=0.5, ls="--")
    cbar = fig.colorbar(sc, ax=axes, shrink=0.8)
    cbar.set_label("log₁₀ λ  (λ = 0 shown at −2.5)")
    fig.suptitle("Free tanh organism: what a lower defect costs")
    fig.savefig(OUT / "cost.png", dpi=150, bbox_inches="tight")


def verdict(rows, schedule) -> bool:
    lines = ["# M3 verdict", "", f"Penalty schedule: {schedule['name']} ({schedule['penalty_steps']} steps). {schedule['reason']}.", ""]
    ok = {}

    zero = [r for r in rows if r["lam"] == 0]
    ok["contraction at λ = 0"] = all(r["delta"] > 0.3 and r["q_eig_max"] < 1 for r in zero)
    lines += ["## 1. λ = 0 contracts", "",
              "Prediction: median δ > 0.3 and the median largest eigenvalue of Q below 1, every seed, both arms "
              "(at λ = 0 the capped arm differs only in that the readout norm cannot grow).", "",
              "| arm | seed | median δ | median largest Q eigenvalue | accuracy | accuracy at 200 steps |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['arm']} | {r['seed']} | {r['delta']:.3f} | {r['q_eig_max']:.3f} | {r['accuracy']:.3f} | {r['accuracy_at_200_steps']:.3f} |" for r in zero]
    lines += ["", f"**{'Holds' if ok['contraction at λ = 0'] else 'Fails'}.**", ""]

    lines += ["## 2. Free arm reaches δ ≈ 0", "",
              "Prediction: for some λ, most seeds (at least 3 of 5) have median δ < 0.05 at accuracy > 99%, loop eigenvalue "
              "moduli within 0.05 of 1, and a median loop orthogonality error under 0.05.", "",
              "Columns after the first two are medians over the five seeds.", "",
              HEADER, "|---|---|---|---|---|---|---|---|---|---|"]
    best = 0
    table = {}
    for arm in ARMS:
        table[arm] = []
        for lam in LAMS:
            sub = [r for r in rows if r["arm"] == arm and r["lam"] == lam]
            n = sum(is_isometric(r) for r in sub)
            med = lambda k: float(np.median([r[k] for r in sub]))
            table[arm].append(f"| {lam:g} | {n} of {len(sub)} | {med('delta'):.4f} | {min(r['delta'] for r in sub):.4f} | "
                              f"{med('q_eig_min'):.2f}–{med('q_eig_max'):.2f} | {med('fisher_orthogonality'):.2f} | "
                              f"{med('accuracy_at_200_steps'):.3f} | {sum(sigma_rank(r) for r in sub) / len(sub):.3f} | "
                              f"{med('tanh_slope_mean'):.2f} | {med('readout_norm'):.2f} |")
            if arm == "free":
                best = max(best, n)
    ok["free arm reaches δ < 0.05"] = best >= 3
    lines += table["free"] + ["", f"**{'Holds' if ok['free arm reaches δ < 0.05'] else 'Fails'}.**", ""]

    free = [r for r in rows if r["arm"] == "free"]
    rho = {name: float(spearmanr([r["delta"] for r in sub], [sigma_rank(r) for r in sub]).statistic)
           for name, sub in (("free", free), ("capped", [r for r in rows if r["arm"] == "capped"]), ("all", rows))}
    ok["robustness falls with δ"] = rho["free"] > 0.5
    status = {s: sum(r["sigma50_status"] == s for r in free) for s in ("below", "crossed", "above")}
    lines += ["## 3. Lower δ costs robustness", "",
              "Prediction: Spearman correlation between σ₅₀ and δ over free-arm runs above 0.5.", "",
              f"Spearman correlation: free arm {rho['free']:.2f}, capped arm {rho['capped']:.2f}, all runs {rho['all']:.2f}. "
              f"Of the {len(free)} free-arm runs, {status['below']} were already under 50% at 200 steps with no noise (σ₅₀ = 0), "
              f"{status['crossed']} crossed 50% on the grid and {status['above']} never fell under 50%.", "",
              f"**{'Holds' if ok['robustness falls with δ'] else 'Fails'}.**", ""]

    capped = [r for r in rows if r["arm"] == "capped" and r["accuracy"] > 0.99]
    low = min(capped, key=lambda r: r["delta"]) if capped else None
    lines += ["## 4. Capped readout (no prediction)", "",
              HEADER, "|---|---|---|---|---|---|---|---|---|---|"] + table["capped"] + [""]
    if low:
        lines += [f"Lowest median δ at accuracy > 99%: {low['delta']:.4f} (λ = {low['lam']:g}, seed {low['seed']}, "
                  f"mean tanh′ {low['tanh_slope_mean']:.2f}).", ""]
    (OUT / "verdict.md").write_text("\n".join(lines))
    (OUT / "summary.json").write_text(json.dumps({"predictions": ok, "spearman": rho, "rows": rows}, indent=1))
    for k, v in ok.items():
        print(f"{'HOLDS' if v else 'FAILS'}  {k}")
    return all(ok.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.smoke:
        return smoke()
    schedule = json.loads((OUT / "schedule.json").read_text())
    keys = {k: schedule[k] for k in ("penalty_steps", "penalty_lr", "penalty_lr_final")}
    jobs = [job(arm, lam, seed, keys) for seed in SEEDS for lam in LAMS for arm in ARMS]
    runner.run_all(jobs, workers=args.workers)
    rows = [row(json.loads(Path(j["out"]).read_text())) for j in jobs]
    figure(rows)
    # A failed prediction is a result, not an error: exit 0 once every run and the verdict exist.
    verdict(rows, schedule)


if __name__ == "__main__":
    main()
