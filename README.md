# Metric-compatible context transport: a model organism

When a recurrent network reads a token, its state-update Jacobian carries tangent vectors (features, steering directions) from the old state to the new one. This repository asks whether that transport preserves the output Fisher metric, so that a direction means the same thing, with the same effect on the output, in every context. It builds small networks where the answer is known, trains ones where it is not, and measures what the property costs.

The task is a cube with one marked face. Each token rotates the cube 90° about a lab axis and the network reports which way the marked face points. The rotations form a group (S₄) whose stabiliser (C₄) makes transport path-dependent: carrying a vector round a loop can rotate it.

## What was found

The plan's hypothesis, written down with its thresholds before the runs, was that a free network can reach isometry at full accuracy on the group task. **It was not supported**: the property holds in an orthogonal network and was never reached by a free tanh one.

| Organism | Isometry defect δ (0 = isometry) | Transported steering over 50 tokens | Noise that halves accuracy at 200 steps (σ₅₀) |
|---|---|---|---|
| Hand-built (exact) | about 1e-16 | flat by construction | not measured |
| Orthogonal, trained | 0.00005–0.034 after 6,000 steps | flat: slope at most 0.0004 per token; direction kept (cosine 1.00) | 0.098–0.117 |
| Tanh, no penalty | 0.79–0.85 (contracts) | decays by −1.3 to −1.8 per token in log KL | 0.154–0.160 |
| Tanh, defect penalty, free readout | 0.060–0.117, never under the 0.05 threshold | not flat, direction not kept | 0–0.076 |
| Tanh on a reset task (control) | 0.9999 on reset tokens | not applicable | above 0.4 |

Ranges are over five seeds (and over seven penalty strengths for the penalised row).

- **Where it holds, it pays off.** In the orthogonal networks a steering vector pushed through the Jacobians keeps its KL effect and its direction for 50 tokens, while the same vector applied unchanged keeps pushing toward the output it was first aimed at and so parts from what the network is tracking (cosine 0.35 with the turned original).
- **The tanh network approaches isometry only by becoming linear.** The penalty moves it into tanh's linear regime (mean slope 0.89–0.95 against 0.17–0.28) with a readout norm 1.9–4.2× larger. With the readout norm capped, δ stays at 0.134 or above.
- **Lower δ costs robustness in the tanh network.** At the strongest penalties the models keep 99.7–100% accuracy at the training length of 24 tokens and fall to 16–48% at 200 tokens with no noise.
- **A per-step defect is not enough.** In the penalised tanh models the measured Fisher pull-back predicts steering decay inside the training length and not beyond it, partly because the Fisher metric has rank 5 in 32 dimensions and vectors return from directions the readout cannot see.
- **Holonomy is there either way.** One vector carried round loops with 0, 1, 2 and 3 quarter turns pushes toward +x, +y, −x and −y in 24 of 25 models.

![δ falls as the fit becomes exact](results/m2_6000steps/delta_vs_excess_loss.png)

![What a lower defect costs](results/m3/cost.png)

![Steering along a trajectory](results/m5/steering.png)

`PLAN.md` holds the full plan, the frozen predictions, every change made to them and why, and a list of what was unexpected. `results/m3/verdict.md` and `results/m5/verdict.md` give the per-seed tables.

## The essay and its interactive figures

`interactive/index.html` is the write-up as one self-contained page, with five figures that run the trained networks in the browser. Open it from a local clone; nothing is fetched. Each figure also exists on its own:

- `interactive/carry.html`: turn the cube and compare a steering vector carried by the network's Jacobians with the same vector left unchanged, in four networks.
- `interactive/loops.html`: carry one vector round four loops that return to the same answer, and see where it points when it gets back.
- `interactive/runs.html`: all 80 runs of the tanh sweep, by isometry defect against noise tolerance, long-run accuracy, linearity and readout size.
- `interactive/plateau.html`: the defect against how exact the fit is, through training of the rotation-constrained network.
- `interactive/step.html`: one step of the network's computation, number by number, and what the same step does to a nudge.

The text of the essay is `blog/post.md`. `uv run python scripts/build_interactive.py` rebuilds every page from the checkpoints and that text, and `node scripts/check_interactive.mjs` checks that the JavaScript reproduces the Python implementation (it agrees to 4e-7 over a 40-token walk in each network).

## The measurement

For a state h, token x and next state h′ = Φ(h, x):

- **Fisher metric** F(h) = Wᵀ(diag p − ppᵀ)W, the output Fisher information pulled back through the linear readout.
- **Test subspace D**: the directions that separate the six task states and that the readout can see.
- **Isometry defect** δ = ‖Q − I‖_F / √r, where Q = VᵀTᵀF(h′)TV, T is the Jacobian ∂Φ/∂h and V is a Fisher-orthonormal basis of D at h.
- **Holonomy**: the product of Jacobians round every token loop up to length 8, tested for orthogonality in the Fisher metric and for the existence of any preserved metric.

All of these are unchanged by an invertible change of hidden coordinates, which the tests check.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/) and a CPU. Every script skips runs whose result file exists, so delete `results/` to start from nothing.

```bash
uv sync
uv run pytest -q                              # about 10 seconds
uv run python scripts/run_m1.py               # hand-built organisms, 1 minute
uv run python scripts/run_m2.py               # orthogonal organism at 3,000 steps, 2 minutes (exits 1: one seed misses)
uv run python scripts/run_m2.py --steps 6000  # 4 minutes
uv run python scripts/run_m3.py --smoke       # fixes the penalty schedule, 6 minutes
uv run python scripts/run_m3.py               # 80 runs, 30 minutes on 6 cores
uv run python scripts/run_m4.py               # reset control, 3 minutes
uv run python scripts/run_m5.py               # steering, 1 minute
uv run python scripts/audit_start_state.py    # needs the checkpoints from the runs above
```

Times are from an Apple M2 Pro. Trained checkpoints go to `checkpoints/`, which is not committed.

## Layout

```
src/ctxtransport/
  tasks.py       cube and reset tasks, the rotation group, sequence sampler
  organisms.py   hand-built, orthogonal and tanh networks behind one interface
  geometry.py    Fisher metric, test subspace, defect, leakage, holonomy
  train.py       base stage, then an optional defect penalty stage
  evaluate.py    everything reported for one model
  steering.py    transported against fixed steering vectors
  runner.py      parallel, resumable jobs
scripts/         one entry point per milestone, plus the build and check for the interactive figures
interactive/     the essay page and the interactive figures, their source and data
blog/post.md     the text of the essay
tests/           59 tests; the hand-built models give known answers
results/         metrics, figures and verdicts for each milestone
```

## Limits

Five seeds per cell, one machine, hidden size 32, one task. The steering walk (62 tokens) is longer than the training length (24), which matters for the penalised tanh models. The prediction of steering decay from Q averages over random directions and is biased toward steeper decay. None of this has been tried on a transformer.
