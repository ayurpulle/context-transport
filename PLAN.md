# Plan: metric-compatible context transport organism

Final version of the 7 Dec 2026 draft by Ayur Pulle. Science and phases are the draft's; the changes are listed in "What changed" with the evidence for each.

## Goal

Find out whether a recurrent network's own state-update Jacobian transports tangent vectors between contexts as an isometry of the output Fisher metric, and what that costs. When the work is done, one command per milestone reproduces: an exact hand-built organism (cube rotations, non-trivial C₄ holonomy), trained orthogonal and free tanh organisms measured across a penalty sweep, a reset-monoid control where isometry fails, and a steering test of the payoff.

**Hypothesis.** On the group task a network reaches isometry defect δ ≈ 0 at full accuracy with non-trivial holonomy; on the reset monoid it cannot; and isometry is paid for in noise robustness, because isometric states are not attracting.

## What changed from the draft

Evidence is from scratch spikes (one seed each, throwaway code in `/tmp/lor/spikes/ctx-transport`), so it grounds design choices and is not a result.

| # | Change | Why |
|---|---|---|
| 1 | Test subspace D gets a coordinate-invariant cutoff (see Design). | Draft says no rank cutoff is needed. In d = 32 the span of reachable-state differences had rank 32 in both trained organisms, while the Fisher has rank 5, so whitening divides by zero. |
| 2 | Whitened holonomy projects with the Fisher metric, not the Euclidean one. | With leakage, the draft's formula moved its eigenvalues by 0.1 under h → Ah; the new one moved by 1e-15. They agree when leakage is zero. |
| 3 | Leakage is measured as a Fisher-norm fraction. | Makes it reparameterisation-invariant. Still no threshold. |
| 4 | "Some compatible metric exists" is tested on the holonomy group, not per loop. | Per-loop unit moduli are necessary only: two maps that each pass had a product with moduli 0.18 and 5.7. |
| 5 | Noise robustness is the cost axis of the phase 3 result. *(confirmed by Ayur, 9 Dec)* | Clean accuracy was 100% at every δ, so accuracy-vs-δ is a flat line. Under the same noise the isometric orthogonal model kept 47% and the contracting tanh model 97%. At λ = 1 the tanh model kept 100% at the training length but only 21% at 200 steps with no noise at all. |
| 6 | Penalty protocol fixed: train at λ = 0, then continue with the penalty. | D is undefined until the six states separate, so a penalty from step 0 is ill-posed. |
| 7 | Amplitude diagnostics on every run, plus one arm with the readout norm capped. δ ≈ 0 reached in the linear regime counts as success. *(confirmed by Ayur, 9 Dec)* | At λ = 0.1 the network lowered δ from 0.69 to 0.078 by moving into tanh's linear regime: mean tanh′ 0.35 → 0.94, readout norm 2.2 → 7.6. The capped arm asks whether δ ≈ 0 exists at finite amplitude. |
| 8 | Phase 2 is framed as pipeline validation in d = 32, and r = 5 is the expected solution. | With orthogonal transitions, an exact fit already implies δ = 0 on D (my argument, not machine-checked). Label smoothing can only be fitted exactly by 2 ⊕ ρ₃; the spike gave r = 5 with loop eigenvalues {1, 1, −1, ±i}. |
| 9 | Sanity break also maps h₀ → S h₀. | Otherwise the model reaches 24 states and loops no longer close. |
| 10 | Phase 5 defines the steering vector, adds a finite-ε run, and reports a KL half-life. | In the quadratic regime "δ ≈ 0 ⇒ flat KL" is close to a restatement of δ. Per-step δ = 0.05 still allows KL to halve in about 14 steps, so "flat" needs its own threshold. |
| 11 | In the tanh organism the representation is identified from loop spectra only. | A trace of transport between two different tangent spaces depends on the basis chosen at each. |
| 12 | Milestones replace calendar weeks; no GPU. | Each spike run took under 3 minutes on the laptop CPU. |

The phase 3 prediction at λ = 0 is no longer blind: the one spike seed contracted (median δ 0.69, loop eigenvalue moduli 0.26–0.74, rotation angles near ±90° and 180°).

## Non-goals

A transformer organism; additive-RNN or GRU comparisons; hidden-state weight decay or normalisation ablations; a λ sweep on the control; training with state noise; a mixed group-plus-reset monoid; the A₅ and SO(3) variants; steering in a pretrained model. All stay extensions, as in the draft.

## Current state

No repository exists. The only code is the two spike scripts `s1_handbuilt.py` and `s2_train.py` in `/tmp/lor/spikes/ctx-transport`; they are reference only and are not copied into the repo unreviewed.

## Design

**Task.** A marked cube face under 90° rotations about lab axes x, y, z and inverses (6 tokens). Target after each token: which of the 6 axis directions ±x, ±y, ±z the face points along. Start state +z. Group S₄, stabiliser C₄. Control: reset monoid with 6 `set-y` tokens and `keep`.

**Model interface.** State update h′ = Φ(h, x), transport T_x(h) = ∂Φ/∂h, logits Wh + b.

$$F(h) = W^\top\left(\mathrm{diag}(p) - pp^\top\right)W$$

**Test subspace D.** Take the six state centroids c_s (mean hidden state per task state on held-out trajectories), their covariance Σ_B, and the mean Fisher F̄ over centroids. D is the span of the eigenvectors of Σ_B F̄ whose eigenvalue μ exceeds 10⁻³ of the largest; r is their number. μ is between-state spread in Fisher units, so the cutoff is invariant under h → Ah. The μ spectrum and the within-state spread are reported for every model. r can never exceed the Fisher's rank (at most 5), so the cutoff only decides anything when the states barely differ along a direction the readout sees; a model with any μ between 10⁻⁴ and 10⁻² of the largest is flagged as having an ill-determined r.

**Isometry defect.** With B an orthonormal basis of D, B^⊤F(h)B = UΛU^⊤ and V = BUΛ^{-1/2}:

$$Q(h,x) = V^\top T_x^\top F(\Phi(h,x))\, T_x V, \qquad \delta = \lVert Q - I_r\rVert_F / \sqrt r$$

Evaluated at visited states, not centroids. The eigenvalues of Q are kept: all below 1 means contraction.

**Fisher leakage.** The share of the Fisher norm of T_x V that falls outside D at the next state, 1 − ‖V′^⊤F′T_xV‖²_F / tr Q, with V′, F′ taken at Φ(h, x). It is identically zero when r equals the Fisher's rank (nothing visible lies outside D) and undefined when tr Q = 0, as on a reset token.

**Holonomy.** For a word w returning the task state, Hol(w) is the product of Jacobians along the visited states and

$$\widetilde{\mathrm{Hol}}(w) = V^\top F(h)\, \mathrm{Hol}(w)\, V$$

All loops up to length 8 are enumerated. A loop is used only if its closure gap ‖Φ_w(h) − h‖ in Fisher norm is under 10% of the smallest between-state distance. The base point is the centroid of the base task state, the closure gap uses the mean Fisher F̄, and loops are grouped by their stabiliser element g ∈ C₄. Both tests are made on individual loops, so that two isometric loops that disagree with each other are not mistaken for a contraction:

- *Some metric is compatible:* start from G = I and repeatedly replace G by the average of H^⊤GH over loops, each stabiliser element carrying equal weight (50 rounds; every iterate is positive definite). Pass if the root mean square over loops of ‖H^⊤GH − G‖_F / ‖G‖_F is under 0.05.
- *The Fisher metric is compatible:* the median over loops of ‖H^⊤H − I‖_F / √r is under 0.05.

The mean holonomy per stabiliser element, H̄_g, is used only to read off the rotation; the spread around it is reported as path dependence.

**Robustness (cost).** Accuracy over steps 150–200 of length-200 sequences with noise σVξ, ξ ~ N(0, I_r), added to the state each step, V whitening F̄ on D, divided by √r so that the noise has root-mean-square Fisher norm σ whatever r is. σ is set to 0, 1, 2, 5, 10, 20 and 40% of the smallest between-state Fisher distance. Summary: σ₅₀, the noise level at which accuracy crosses 50%, interpolated linearly in log σ between grid points; taken as 0 if the model is already below 50% without noise and reported as "above 40%" if it never crosses. "Accuracy" without qualification means held-out accuracy at the training length of 24; the σ = 0 entry here is the long-horizon accuracy and is reported on its own as well.

**Amplitude diagnostics.** Centroid radius, mean and minimum tanh′ over visited states, ‖W‖_F of the readout, smallest eigenvalue of F on D.

**Steering.** At a base state h_A the vector is the natural gradient in D toward a chosen wrong output y*, v = V V^⊤∇_h log p(y* | h_A), scaled to Fisher norm ε. Two scales: ε_small with KL ≈ 1e-4 and ε_large with KL ≈ 0.3 nat at h_A. After t ≤ 50 further tokens the state receives either the transported vector T_t⋯T_1 v or the fixed v.

**Training.** d = 32, sequences of length 24, batch 256, Adam, label smoothing 0.1, 3,000 steps at lr 3e-3. Penalty stage: 3,000 more steps at lr 1e-3 with loss + λ·mean δ² over 1,024 sampled (state, token) pairs per batch; B is recomputed every 100 steps and held constant in the gradient; whitening by Cholesky with ridge 1e-9.

**Repository** `context-transport` (built at `~/code/context-transport`; since 9 Dec at `~/Documents/context-transport`, with a private GitHub remote at github.com/ayurpulle/context-transport):

```
pyproject.toml              uv project: numpy, scipy, torch, matplotlib, pytest
src/ctxtransport/
  tasks.py                  cube and reset tables, sequence sampler, group element of a word
  geometry.py               fisher, find_subspace, defect, fisher_leakage, holonomy, common_metric
  organisms.py              HandBuilt, OrthRNN, TanhRNN: step(h, tok), jacobian(h_next, tok), logits(h)
  train.py                  train(config) -> checkpoint, with the penalty stage
  evaluate.py               evaluate(checkpoint) -> metrics JSON
  steering.py               phase 5
scripts/run_m1.py … run_m5.py   one entry point per milestone
tests/                      test_tasks.py, test_geometry.py, test_handbuilt.py
results/mN/                 metrics JSON and figures, committed
PLAN.md                     this plan, with the progress log
```

```mermaid
graph LR
  M1[M1 hand-built + metrics] --> M2[M2 orthogonal]
  M1 --> M3[M3 tanh sweep]
  M1 --> M4[M4 reset control]
  M2 --> M5[M5 steering]
  M3 --> M5
```

## Decisions

| Decision | Alternative | Why |
|---|---|---|
| Label smoothing 0.1 keeps the softmax unsaturated. | Fixed β; readout weight decay. | One knob, and the optimum is known. It selects r = 5; both r = 3 and r = 5 still count. |
| Penalty continues from the λ = 0 model of the same seed. | Penalty from step 0. | See change 6. It also makes each λ a paired comparison against its own λ = 0 start. |
| Capped arm projects ‖W‖_F back to its λ = 0 value after every step. | Readout weight decay. | A hard cap removes the escape exactly; weight decay adds a second strength to tune. |
| Thresholds are frozen here before M3 runs. | Tune after seeing results. | Any later change goes in the decision log with its reason. |
| Laptop CPU only, 5 seeds. | Rented GPU. | 80 runs at about 3 minutes each. |
| Sweep runner skips finished runs and runs under `caffeinate -i`. | Plain loop. | The laptop went offline repeatedly during the spikes. |

## Risks

| Risk | Settled by |
|---|---|
| δ < 0.05 may not be reachable by the penalty: the spike reached 0.078, 0.063 and 0.064 at λ = 0.1, 1 and 10 after 3,000 penalty steps, a plateau that did not move with λ. | M3 smoke run first: one seed at λ = 1 for 10,000 penalty steps with the learning rate decayed to 1e-4. If that passes 0.05, the sweep uses that schedule; if not, the sweep runs at 3,000 steps and the failure is the result. |
| δ ≈ 0 may exist only in the linear limit of tanh. | M3 capped arm. Either outcome is reported. |
| The D cutoff may pick r wrongly when the spectrum has no gap. | M1 embedded test; μ spectrum reported per model; a gap under 100× flags the model. |
| States may be clouds, not points, in near-isometric models, since nothing pulls them back. | Within-state spread reported; loops gated on closure gap. |
| Per-step δ under threshold still compounds over a trajectory. | M5 half-life, compared with the prediction from the eigenvalues of Q. |
| My argument that exact fit implies δ = 0 in phase 2 may be wrong. | M2 measures δ against excess loss; a floor in δ refutes it. |

## Milestones

**M1. Hand-built organism and measurement library.** *Depends on:* none.
- *Outcome:* the exact cube model and every metric in Design, tested.
- *Changes:* `pyproject.toml`, `tasks.py`, `geometry.py`, `organisms.py` (HandBuilt), `tests/`, `scripts/run_m1.py`.
- *Verification:* `uv run pytest -q` passes; `uv run python scripts/run_m1.py` writes `results/m1/metrics.json`.
- *Done when:* for β ∈ {0.5, 2, 5}, δ < 1e-10 on all 36 (state, token) pairs; whitened holonomy orthogonal to 1e-10 with angles {0, ±90°, 180°}; δ and holonomy spectra change by under 1e-9 under a random invertible A; sanity break (S = I + 0.25·Gaussian, h₀ → S h₀) gives 6 states, 100% accuracy, median δ > 0.5, moduli within 1e-9 of 1, "some metric" passes and "Fisher metric" fails; the hand-built model embedded in ℝ³² with 29 rotating unobservable dimensions gives r = 3 and δ < 1e-10; the hand-built 2 ⊕ ρ₃ model gives r = 5 and δ < 1e-10; the same model with its two extra state coordinates scaled by 10⁻³ gives r = 3 against a rank-5 Fisher.

**M2. Orthogonal trained organism.** *Depends on:* M1.
- *Outcome:* h′ = W_x h with W_x ∈ O(32), fixed random h₀, free linear readout, 5 seeds.
- *Changes:* `organisms.py` (OrthRNN, parametrisation cached once per batch), `train.py`, `evaluate.py`, `scripts/run_m2.py`.
- *Verification:* `uv run python scripts/run_m2.py` writes `results/m2/` with one JSON per seed and a δ-versus-excess-loss figure.
- *Done when:* every seed has accuracy > 99.9% at length 200; median δ < 0.05; r ∈ {3, 5} with no μ between 10⁻⁴ and 10⁻² of the largest; character multiplicities within 0.05 of integers, matching ρ₃ or 2 ⊕ ρ₃, from the trace on D of one word per conjugacy class of S₄; both holonomy tests pass.

**M3. Free tanh organism, penalty sweep, cost.** *Depends on:* M1.
- *Outcome:* h′ = tanh(W_x h + b_x), learned h₀; λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10} × 5 seeds × {free, capped readout} = 80 runs, each with all metrics.
- *Changes:* `organisms.py` (TanhRNN), penalty stage in `train.py`, robustness and amplitude diagnostics in `evaluate.py`, `scripts/run_m3.py`.
- *Verification:* `uv run python scripts/run_m3.py --smoke` (one seed, λ ∈ {0, 0.1}, then the 10,000-step λ = 1 run from Risks) shows the penalty falling and fixes the penalty schedule; then the full run writes `results/m3/` and the figure of σ₅₀ against δ, coloured by λ, one panel per arm.
- *Done when:* 80 metric files exist, the figure exists, and the verdict against these frozen predictions is written to `results/m3/verdict.md`:
  - λ = 0: median δ > 0.3, and the median over visited (state, token) pairs of the largest eigenvalue of Q is below 1 (contraction).
  - Free arm: some λ has median δ < 0.05 at accuracy > 99%, loop moduli within 0.05 of 1, whitened holonomy orthogonal within 0.05.
  - σ₅₀ falls as δ falls (Spearman correlation over runs > 0.5).
  - Capped arm: no prediction; report the lowest δ reached at accuracy > 99%.

**M4. Negative control.** *Depends on:* M1; uses `train.py` from M3.
- *Outcome:* the tanh organism on the reset monoid, λ = 0, 5 seeds.
- *Changes:* `scripts/run_m4.py`.
- *Verification:* `uv run python scripts/run_m4.py` writes `results/m4/`.
- *Done when:* accuracy > 99% and median δ > 0.9 on reset tokens for every seed; δ on `keep` reported without a threshold.

**M5. Payoff test.** *Depends on:* M2, M3.
- *Outcome:* transported against fixed steering on the M2 models, the M3 λ = 0 models and the lowest-δ M3 models of each arm.
- *Changes:* `steering.py`, `scripts/run_m5.py`.
- *Verification:* `uv run python scripts/run_m5.py` writes `results/m5/` with KL-against-t curves at both ε.
- *Done when* (the slope band was replaced on 9 Dec, see the decision log)*:* KL(2ε)/KL(ε) is within 3.8–4.2 at ε_small; and the verdict is written against: slope of log KL against t for transported vectors within ±0.02 per step where median δ < 0.05, and below −0.05 for λ = 0 models; cosine between Δp and the permuted original Δp above 0.95 for transported vectors and lower for fixed ones; measured half-life within a factor 2 of the prediction from Q; one worked example of two paths to the same state giving equal KL and different target outputs.

**Project verdict.** The hypothesis is supported if M3's free-arm prediction holds, M4 holds, and M5's slope prediction separates the low-δ models from the λ = 0 models.

## Execution rules

- `uv run pytest -q` passes before every commit. One commit per milestone on `main`; results JSON and figures are committed.
- Every run takes its seed from the config and writes its config beside its metrics.
- A failed prediction is a result: record it and continue. Never adjust a threshold to pass.
- Stop and ask only before creating a remote, spending on compute, or changing a hypothesis or threshold.

## Progress log

**Progress**
- [x] M1 hand-built organism and measurement library — 9 Dec 2026. 40 tests pass; `scripts/run_m1.py` passes 34 of 34 criteria (`results/m1/metrics.json`), loops to length 8 (336,178 per base state).
- [x] M2 orthogonal trained organism — 9 Dec 2026. At the planned 3,000 steps 4 of 5 seeds meet every criterion; seed 1 has median δ 0.0502 against the 0.05 threshold, or 0.0490 if transitions out of the start state are left out (`results/m2/`, `results/audit/start_state.json`). At 6,000 steps all 5 pass (`results/m2_6000steps/`). All ten models use 2 ⊕ ρ₃ (r = 5), 100% accuracy at 200 steps.
- [x] M3 free tanh organism, penalty sweep, cost — 9 Dec 2026. 80 runs; `results/m3/verdict.md`. λ = 0 contracts (holds); free arm reaches δ < 0.05 (fails: lowest δ in any run 0.060, lowest median over seeds 0.064); robustness falls with δ (holds, Spearman 0.81); capped arm lowest δ 0.134.
- [x] M4 negative control — 9 Dec 2026. All 5 seeds: accuracy 100%, median δ on reset tokens 0.9999 or more (`results/m4/summary.json`).
- [x] M5 payoff test — 9 Dec 2026. 25 models in five groups; `results/m5/verdict.md`. Orthogonal models: flat and direction-preserving (holds). No-penalty tanh: fast decay (holds). Every tanh group: slope over 50 tokens is not within 0.02 of the slope Q predicts, and the transported effect is not the rotated original (fails). Quadratic-regime check fails as written.
- [x] Independent code review and full reproduction from a fresh clone — 9 Dec 2026. Every model was retrained from nothing in a fresh clone; all 131 result files match the committed ones to a relative 1e-6, and both verdict files match word for word. See the decision log for what the review changed.

**Surprises**

Ranges are over individual runs unless they say otherwise.

- 9 Dec 2026 (M5): in the penalised tanh models with a free readout and λ = 10, Q predicts the transported vector's decay inside the training length and not beyond it. Over the first 12 walk steps the slopes are −0.046 to −0.069 per token against predictions of −0.046 to −0.071. Over all 50 steps the KL turns round and grows (slopes +0.043 to +0.063). Models were trained, and Q measured, on 24 tokens; the walk is 12 + 50. In the capped λ = 10 group the prediction is off even inside the training length (−0.031 to −0.088 against −0.12 to −0.15).
- 9 Dec 2026 (M5): part of that growth comes through directions the readout cannot see. Dropping the invisible part of the vector after every step moves the 50-step slopes of the free λ = 10 group from +0.043…+0.063 to −0.033…+0.016. The Fisher metric has rank 5 in 32 dimensions, so a per-step isometry on D says nothing about what leaves D and returns later.
- 9 Dec 2026 (M5): in the λ = 0.03 group, where every seed still holds 200 steps, the transported vector decays throughout (−0.021 to −0.061 per token over 50 steps), more slowly than the −0.075 to −0.080 that Q predicts.
- 9 Dec 2026 (M5): the slope "Q predicts" is biased toward steeper decay. It averages over random directions, and a transported vector turns toward the slowest-decaying ones. In the no-penalty models the measured slope (−1.32 to −1.77) is less steep than predicted (−1.63 to −1.89) by 0.06 to 0.31.
- 9 Dec 2026 (M5): the quadratic-regime check fails for every model as written: KL(2ε)/KL(ε) is 4.12–4.30 at KL ≈ 1e-4 and 4.01–4.03 at a tenth of that vector. The vector points at an output with probability 0.017, so the cubic term is large. The slopes use the quadratic form itself, which this does not affect.
- 9 Dec 2026 (M5): a vector with Fisher norm √0.6 has an actual KL of about 3 nats, not 0.3, for the same reason. The large vector is now scaled per model so that its actual KL is 0.3 nat.
- 9 Dec 2026 (M5): holonomy shows whether or not the model is isometric. One vector carried round loops with 0, 1, 2 and 3 quarter turns pushes toward +x, +y, −x and −y in 24 of 25 models; the exception is one no-penalty tanh model (seed 1). In the last loop (x, z back, y) every turn moves the marked face and none spins it in place.
- 9 Dec 2026 (M5): "the same state" after a loop holds only for what the readout sees. The visible part returns to within 6% of the between-state distance in every model; the full 32-dimensional state returns to within 0–9% of its norm in the orthogonal models and 5–57% in the no-penalty tanh models.
- 9 Dec 2026 (M5): the unchanged vector is not a failed version of the carried one; it is a different feature. In all 25 trained models the output it raises most is the one it was first aimed at (+x) at every step, which is where the painted arrow points one step in six. With a linear readout an unchanged vector is the same logit shift at every state. The carried vector follows the arrow (every step in the orthogonal models) and has a lab-frame cosine of 0.01 with its original effect.
- 9 Dec 2026 (M3): the penalty never brought the tanh organism under δ = 0.05. Penalised free-arm runs span 0.060 to 0.117; the median over seeds falls from 0.116 at λ = 0.01 to 0.064 at λ = 10; the one 10,000-step run reached 0.052. Every penalised free-arm model sits in tanh's near-linear regime (mean tanh′ 0.89–0.95 against 0.17–0.28 unpenalised) with a readout norm 1.9–4.2× larger. With the readout norm capped, δ stays at 0.13 or above.
- 9 Dec 2026 (M3): a per-step δ of 0.06–0.12 does not give isometric loops. The median loop orthogonality error is 0.48–0.73 in the penalised free-arm models and 0.74–1.14 in the capped ones; the smallest eigenvalue of Q (0.78–0.89, free arm) compounds over up to 8 steps.
- 9 Dec 2026 (M3): at λ ≥ 3 the free-arm models keep 99.7–100% accuracy at the training length of 24 and fall to 16–48% at 200 steps with no noise. The orthogonal models (δ near 0) hold 100% at 200 steps, so this is not a consequence of isometry itself.
- 9 Dec 2026 (M4): the `keep` token is not an isometry either (median δ 0.71–0.79): the network contracts onto its six states on every token.
- 9 Dec 2026 (M2): δ is set by how exact the fit is. It falls as the square root of the excess loss (log-log slope 0.49 over excess losses from 1e-15 to 1e-3; δ/√excess between 1.3 and 5.8 for the middle 80% of logged points), with no floor (`results/m2_6000steps/delta_vs_excess_loss.png`). This confirms change 8.
- 9 Dec 2026 (M2): every seed first sits on a plateau at excess loss 0.043 where r = 3 (the antipodal ρ₃ solution, which cannot fit the smoothed labels), then moves to r = 5. Seeds leave the plateau at different times, which is why seed 1 misses the threshold at 3,000 steps.
- 9 Dec 2026 (M2): δ at the last step depends on where training stops. With a constant learning rate the loss spikes late in training and δ follows it: seed 3 reached δ ≈ 1e-6 at step 5,800 and ended at 0.034.
- 7 Dec 2026 (spike): the penalty lowers δ by linearising the tanh network, not by finding a saturated isometric solution.
- 7 Dec 2026 (spike): median δ stalled near 0.06 for λ = 0.1, 1 and 10, above the 0.05 threshold.
- 7 Dec 2026 (spike): at λ = 1 the tanh model fails at 200 steps with no noise (21%) while staying at 100% at the training length of 24.

**Decision log**
- 7 Dec 2026: changes 1–12 above adopted over the draft. Changes 5 and 7 and the repository location were assumptions at this point.
- 9 Dec 2026: Ayur confirmed all three: noise robustness is the cost axis; δ ≈ 0 in the linear regime counts as success, with the capped-readout arm added; local repo at `~/code/context-transport`, no GitHub remote. No change to the plan's content.

- 9 Dec 2026, after an independent cold read of the plan (subagent, numpy checks of the hand-built model), before any M1 result:
  - "Some metric" test redefined as above. The draft version averaged holonomies per element first, which shows a fake contraction when two isometric loops disagree, and it could not fail on an exact representation. The new version is checked against four unit cases: accepts a conjugated rotation group, accepts isometric loops that disagree, rejects an unbounded pair, rejects a contraction.
  - Both holonomy tests are made per loop; the 0.05 threshold for the Fisher test applies to the median over loops.
  - M1 gained two fixtures, because three of its original criteria could not fail: the invariance check now also runs on the sanity-break model (where δ is not zero), and the cutoff is exercised by a rank-5 model whose states barely separate along two directions. The hand-built 2 ⊕ ρ₃ model is added because it is the solution trained models are expected to find.
  - "μ gap over 100×" dropped: r cannot exceed the Fisher's rank, so the gap is infinite whenever r = 5. Replaced by the flag on μ near the cutoff.
  - Leakage: documented as identically zero at r = rank F and undefined on reset tokens.
  - σ₅₀: noise scaled by 1/√r, finer grid, interpolation and censoring rules stated.
  - M2 characters: taken from one word per conjugacy class, since loops only give the C₄ elements.
  - Whitening uses a Cholesky factor, not the eigendecomposition written in the draft; the reported numbers are the same and the gradient is stable. No ridge in measurement code; ridge 1e-9 only in the training penalty.
  - Not changed: M4's δ > 0.9 on reset tokens. The reviewer doubts it by argument; the spike measured 0.9995. If it fails, that is a result.
  - M5's slope band: Ayur chose (9 Dec) to compare each model's slope with the slope its measured Q predicts, within ±0.02, and to require the orthogonal models to be flat within ±0.02. This replaces "within ±0.02 where median δ < 0.05".
- 9 Dec 2026: M2 was also run at 6,000 steps, as an addition, not a replacement: the 3,000-step verdict stands as a miss on one seed. M5 uses the 6,000-step models.
- 9 Dec 2026: M3's "some λ" is read as: at some λ, at least 3 of 5 seeds meet every free-arm condition. Fixed before the sweep ran.
- 9 Dec 2026, after an independent review of the code and results (subagent; it recomputed δ from autograd Jacobians and a KL Hessian on three checkpoints, and checked Jacobian transport against real perturbations run forward) and a full reproduction from a fresh clone. The review found no error in the measurements (its δ: 0.07136, 0.8020 and 4.70e-5 against 0.07136, 0.8077 and 4.60e-5 here, on a different sample of states). It did find errors in selection, verdict logic and wording, all fixed:
  - M5's fifth group was chosen by the median over seeds, which picked λ = 1 although two of its seeds fall to 58% and 80% at 200 steps. It now requires every seed above 99%, which gives λ = 0.03, and was rerun.
  - M5 verdict lines now cover the models the plan names: the cosine criterion and the Q-slope comparison are judged on every group, not only the orthogonal and low-δ ones. More lines fail as a result; the project verdict is unchanged.
  - M3's free-arm criterion no longer also requires the "some metric" residual, which the plan does not ask for there, and the λ = 0 prediction is judged on both arms. Neither changes a result.
  - The large-vector slope is fitted only while the KL is above 1e-12; before, the no-penalty models showed slopes of −10 to −15 that were float round-off.
  - Several ranges in the Surprises and Outcome sections were medians presented as ranges, or overstated ("every model", "matches inside the training length"). They are rewritten from the result files.
  - Tests added for what the hand-built models cannot show: Jacobian transport against a real perturbation in a tanh network, loops that fail the closure gate, the Fisher norm of the robustness noise, and the penalty stage with the readout cap.
- 9 Dec 2026, after comments on the essay (from another model, checked here before use): M5 gained a fourth loop and a "two frames" table (does each vector push toward the output first aimed at, or toward the arrow painted on the cube), and reports how far the full hidden state is from closing after a loop. The frozen criteria are unchanged. One comment was not adopted: that a tanh fixed point must contract because (1 − x²)·artanh(x)/x < 1. That holds for a map with no bias; these networks have a bias per token, so it is not a proof here, and the essay keeps the saturation argument as an unproven reading.
- 10 Dec 2026: the fourth loop was replaced. The first choice (x, y, x back) was described as having no turn about the marked axis, but its middle turn is about y while the face points along −y, which is a spin in place. The new loop (x, z back, y) moves the face at every turn: up, −y, −x, up. Its twist is the same three-quarter turn. M5 was rerun; the frozen verdicts are unchanged.
- 9 Dec 2026: choices the plan had not stated, now stated. The reported median δ includes transitions out of the learned start state (1 in 24, the same six pairs repeated); leaving them out changes it by at most 3.4% (`results/audit/start_state.json`), enough to move M2's seed 1 from 0.0502 to 0.0490. σ₅₀ is interpolated linearly, not in log σ, below the first non-zero noise level. The readout cap is the norm at the end of the base stage (2.19 for seed 0), not the norm of the finished λ = 0 model (2.08). Steering always starts from states at +z, points toward +x, and follows a 12-token burn-in. Every model is evaluated on the same seed-0 token sequences.
- 9 Dec 2026: M5 reports four diagnostics added after its first run and marked as such: the slope over the first 12 walk steps, the slope with the invisible part of the vector dropped, accuracy along the walk, and the quadratic ratio at a tenth of the small vector. The frozen criteria are judged on the planned quantities.
- 9 Dec 2026: M5 gains a fifth group, the lowest-δ free-arm penalty strength whose models still hold 99% accuracy at 200 steps (λ = 1). The lowest-δ group proper (λ = 10) fails at long horizons, and M5's trajectories run to 62 tokens.
- 9 Dec 2026: M3 schedule. The smoke run at λ = 1 with 10,000 penalty steps and a decayed learning rate reached median δ 0.0518, not under 0.05, so by the rule in Risks the sweep uses 3,000 steps.

**Outcome** (9 Dec 2026)

Against the project verdict rule (M3's free-arm prediction holds, M4 holds, M5's slope separates low-δ from no-penalty models): **not supported as stated**, because M3's free-arm prediction fails. In parts:

- *The property is real and measurable.* The hand-built organisms are exact Fisher isometries with C₄ holonomy, and the orthogonal trained organism learns the same thing (2 ⊕ ρ₃, δ falling as the square root of the excess loss with no floor). There, transported steering keeps its KL (|slope| at most 0.0004 per token over 50 tokens) and its direction (cosine 0.999–1.000 against 0.347 for a fixed vector).
- *A free tanh network does not get there.* Unpenalised it contracts (median δ 0.79–0.85). Penalised, it lowers δ only by moving into tanh's linear regime with a larger readout, and no run went below 0.060; with the readout norm capped, none went below 0.134. No run met δ < 0.05.
- *The control holds.* On the reset monoid δ is 0.9999 or more on reset tokens for all five seeds.
- *Lower δ costs robustness in the tanh organism.* σ₅₀ is 0.154–0.160 for the contracting tanh models and 0–0.076 for penalised free-arm ones; at λ ≥ 3 those fail at 200 steps with no noise at all. The orthogonal models, at δ near 0, sit between at 0.098–0.117.
- *δ predicts steering decay only coarsely.* It orders the groups: flat for the orthogonal models, −0.02 to −0.06 per token for the stable penalised tanh models, −1.3 to −1.8 for the unpenalised ones. The quantitative prediction from Q is within 0.02 only for the orthogonal models; for the free λ = 10 group it holds over the first 12 steps and fails beyond the training length. In no tanh group is the transported effect the rotated original (cosines 0.17–0.54).

What did not ship: five seeds per cell on one machine; the per-loop holonomy tests were never met by a tanh model, so their thresholds were only exercised on the hand-built and orthogonal models; the predictor of steering decay from Q is crude (see Surprises).

What follows from the results, none of it started:
- Define the defect on multi-step transport (or add the return of invisible components to it), since the per-step defect on D misses what M5 found.
- Train and measure at the horizon the steering test uses, or with a length curriculum, before reading anything into long walks.
- Give the tanh organism a route to isometry that is not the linear limit (the capped arm found none at this width), or state the result as: isometry in this architecture was approached only through the linear limit.
