# M5 verdict

Slopes are per token, of mean log KL of the transported vector, fitted over 50 tokens. The small-vector slope uses the quadratic form ½uᵀFu, which is exact in the limit of a small vector; the large-vector slope uses the KL itself (0.3 nat at the base state) and is fitted only while that KL is above 1e-12.

"Slope Q predicts" is the mean one-step change in log KL for a randomly oriented vector in D. It is biased toward steeper decay, because a transported vector turns toward the slowest-decaying directions; in the no-penalty models, where nothing else interferes, the measured slope is less steep than it by 0.06 to 0.31.

| models | seed | median δ | slope, transported | slope Q predicts | slope, large vector | slope, fixed | cosine, transported | cosine, fixed | half-life (tokens) | predicted half-life |
|---|---|---|---|---|---|---|---|---|---|---|
| orthogonal (M2, 6,000 steps) | 0 | 0.0000 | +0.0000 | -0.0000 | +0.0000 | +0.0005 | 1.000 | 0.347 | — | — |
| orthogonal (M2, 6,000 steps) | 1 | 0.0009 | +0.0000 | -0.0000 | +0.0000 | +0.0005 | 1.000 | 0.347 | — | — |
| orthogonal (M2, 6,000 steps) | 2 | 0.0150 | +0.0001 | +0.0014 | +0.0000 | +0.0006 | 1.000 | 0.347 | — | — |
| orthogonal (M2, 6,000 steps) | 3 | 0.0337 | +0.0004 | +0.0005 | +0.0000 | +0.0011 | 0.999 | 0.347 | — | — |
| orthogonal (M2, 6,000 steps) | 4 | 0.0005 | +0.0000 | -0.0000 | +0.0000 | +0.0005 | 1.000 | 0.347 | — | — |
| tanh, no penalty | 0 | 0.8077 | -1.4288 | -1.6853 | -1.4889 | +0.0005 | 0.270 | 0.347 | 0.5 | 0.4 |
| tanh, no penalty | 1 | 0.8461 | -1.7686 | -1.8286 | -1.7696 | +0.0005 | 0.204 | 0.347 | 0.4 | 0.4 |
| tanh, no penalty | 2 | 0.8374 | -1.5901 | -1.8905 | -1.6893 | +0.0005 | 0.345 | 0.347 | 0.4 | 0.4 |
| tanh, no penalty | 3 | 0.7874 | -1.3190 | -1.6297 | -1.3634 | +0.0005 | 0.247 | 0.347 | 0.5 | 0.4 |
| tanh, no penalty | 4 | 0.8356 | -1.6386 | -1.8698 | -1.6730 | +0.0005 | 0.220 | 0.347 | 0.4 | 0.4 |
| tanh, lowest δ, free readout (λ = 10) | 0 | 0.0660 | +0.0462 | -0.0525 | +0.0154 | +0.0167 | 0.467 | 0.330 | — | 13.2 |
| tanh, lowest δ, free readout (λ = 10) | 1 | 0.0840 | +0.0627 | -0.0712 | +0.0272 | +0.0196 | 0.224 | 0.277 | — | 9.7 |
| tanh, lowest δ, free readout (λ = 10) | 2 | 0.0600 | +0.0620 | -0.0461 | +0.0249 | +0.0307 | 0.306 | 0.243 | — | 15.0 |
| tanh, lowest δ, free readout (λ = 10) | 3 | 0.0632 | +0.0428 | -0.0493 | +0.0143 | +0.0187 | 0.536 | 0.313 | — | 14.1 |
| tanh, lowest δ, free readout (λ = 10) | 4 | 0.0637 | +0.0609 | -0.0464 | +0.0202 | +0.0326 | 0.382 | 0.205 | — | 14.9 |
| tanh, lowest δ, capped readout (λ = 10) | 0 | 0.1562 | +0.0666 | -0.1383 | +0.0295 | +0.0031 | 0.179 | 0.174 | — | 5.0 |
| tanh, lowest δ, capped readout (λ = 10) | 1 | 0.1338 | +0.0515 | -0.1203 | +0.0136 | +0.0043 | 0.172 | 0.272 | — | 5.8 |
| tanh, lowest δ, capped readout (λ = 10) | 2 | 0.1620 | +0.0079 | -0.1479 | -0.0114 | +0.0010 | 0.218 | 0.193 | — | 4.7 |
| tanh, lowest δ, capped readout (λ = 10) | 3 | 0.1599 | +0.0745 | -0.1461 | +0.0352 | +0.0035 | 0.222 | 0.178 | — | 4.7 |
| tanh, lowest δ, capped readout (λ = 10) | 4 | 0.1579 | +0.0020 | -0.1500 | -0.0189 | -0.0002 | 0.303 | 0.225 | — | 4.6 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 0 | 0.1023 | -0.0607 | -0.0801 | -0.0914 | +0.0011 | 0.278 | 0.348 | 11.4 | 8.6 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 1 | 0.1010 | -0.0210 | -0.0756 | -0.0503 | -0.0007 | 0.539 | 0.348 | 33.0 | 9.2 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 2 | 0.0955 | -0.0529 | -0.0794 | -0.0812 | +0.0030 | 0.492 | 0.343 | 13.1 | 8.7 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 3 | 0.0971 | -0.0468 | -0.0753 | -0.0774 | +0.0024 | 0.436 | 0.344 | 14.8 | 9.2 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 4 | 0.0988 | -0.0336 | -0.0790 | -0.0584 | -0.0004 | 0.186 | 0.345 | 20.6 | 8.8 |

## Predictions

- **Fails**: quadratic regime (KL(2ε)/KL(ε) within 3.8–4.2, every model)
- **Holds**: orthogonal models flat (|slope| < 0.02)
- **Holds**: slope within 0.02 of the slope Q predicts — orthogonal (M2, 6,000 steps)
- **Fails**: slope within 0.02 of the slope Q predicts — tanh, no penalty
- **Fails**: slope within 0.02 of the slope Q predicts — tanh, lowest δ, free readout (λ = 10)
- **Fails**: slope within 0.02 of the slope Q predicts — tanh, lowest δ, capped readout (λ = 10)
- **Fails**: slope within 0.02 of the slope Q predicts — tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03)
- **Holds**: no-penalty models decay (slope < −0.05)
- **Holds**: transported effect is the rotated original (cosine > 0.95) and fixed is lower — orthogonal (M2, 6,000 steps)
- **Fails**: transported effect is the rotated original (cosine > 0.95) and fixed is lower — tanh, no penalty
- **Fails**: transported effect is the rotated original (cosine > 0.95) and fixed is lower — tanh, lowest δ, free readout (λ = 10)
- **Fails**: transported effect is the rotated original (cosine > 0.95) and fixed is lower — tanh, lowest δ, capped readout (λ = 10)
- **Fails**: transported effect is the rotated original (cosine > 0.95) and fixed is lower — tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03)
- **Fails**: half-life within a factor 2 of the prediction, where both are defined (10 of 25 models)
- **Holds**: slope separates the low-δ free models from the no-penalty models

## Two paths to the same state

One vector fitted at +z toward +x, carried round three loops that return to +z. Medians over 64 base states. In 24 of 25 models all three loops push toward the expected output; the exceptions: tanh, no penalty, seed 1.

| models | seed | loop | KL / original | pushes toward | expected | share pushing as expected | return gap / between-state distance |
|---|---|---|---|---|---|---|---|
| orthogonal (M2, 6,000 steps) | 0 | x then x^-1 (no turn) | 1.000 | +x | +x | 1.00 | 0.000 |
| orthogonal (M2, 6,000 steps) | 0 | z (quarter turn) | 1.000 | +y | +y | 1.00 | 0.000 |
| orthogonal (M2, 6,000 steps) | 0 | z z (half turn) | 1.000 | -x | -x | 1.00 | 0.000 |
| tanh, no penalty | 0 | x then x^-1 (no turn) | 0.079 | +x | +x | 1.00 | 0.000 |
| tanh, no penalty | 0 | z (quarter turn) | 0.257 | +y | +y | 1.00 | 0.000 |
| tanh, no penalty | 0 | z z (half turn) | 0.063 | -x | -x | 1.00 | 0.000 |
| tanh, lowest δ, free readout (λ = 10) | 0 | x then x^-1 (no turn) | 0.820 | +x | +x | 1.00 | 0.008 |
| tanh, lowest δ, free readout (λ = 10) | 0 | z (quarter turn) | 0.936 | +y | +y | 1.00 | 0.030 |
| tanh, lowest δ, free readout (λ = 10) | 0 | z z (half turn) | 0.912 | -x | -x | 1.00 | 0.031 |
| tanh, lowest δ, capped readout (λ = 10) | 0 | x then x^-1 (no turn) | 0.768 | +x | +x | 1.00 | 0.019 |
| tanh, lowest δ, capped readout (λ = 10) | 0 | z (quarter turn) | 0.879 | +y | +y | 1.00 | 0.048 |
| tanh, lowest δ, capped readout (λ = 10) | 0 | z z (half turn) | 0.814 | -x | -x | 1.00 | 0.047 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 0 | x then x^-1 (no turn) | 0.808 | +x | +x | 1.00 | 0.004 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 0 | z (quarter turn) | 0.893 | +y | +y | 1.00 | 0.009 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 0 | z z (half turn) | 0.874 | -x | -x | 1.00 | 0.009 |

## Diagnostics (added after the first run; not part of the frozen criteria)

Models were trained and Q was measured on sequences of 24 tokens. The walk here is 12 tokens of burn-in plus 50, so only its first 12 steps lie inside the training length. "Projected" transport drops, after every step, the part of the vector the readout cannot see.

| models | seed | slope Q predicts | slope, first 12 steps | slope, all 50 steps | slope, projected, all 50 | cosine, first 12 steps | accuracy at walk step 12 / 25 / 50 | KL(2ε)/KL(ε) at ε | at ε/10 |
|---|---|---|---|---|---|---|---|---|---|
| orthogonal (M2, 6,000 steps) | 0 | -0.0000 | +0.0000 | +0.0000 | -0.0000 | 1.000 | 1.00 / 1.00 / 1.00 | 4.298 | 4.029 |
| orthogonal (M2, 6,000 steps) | 1 | -0.0000 | +0.0000 | +0.0000 | +0.0000 | 1.000 | 1.00 / 1.00 / 1.00 | 4.298 | 4.029 |
| orthogonal (M2, 6,000 steps) | 2 | +0.0014 | +0.0002 | +0.0001 | +0.0000 | 1.000 | 1.00 / 1.00 / 1.00 | 4.298 | 4.029 |
| orthogonal (M2, 6,000 steps) | 3 | +0.0005 | -0.0001 | +0.0004 | +0.0007 | 1.000 | 1.00 / 1.00 / 1.00 | 4.299 | 4.029 |
| orthogonal (M2, 6,000 steps) | 4 | -0.0000 | +0.0000 | +0.0000 | +0.0000 | 1.000 | 1.00 / 1.00 / 1.00 | 4.298 | 4.029 |
| tanh, no penalty | 0 | -1.6853 | -1.4538 | -1.4288 | -1.5027 | 0.480 | 1.00 / 1.00 / 1.00 | 4.298 | 4.029 |
| tanh, no penalty | 1 | -1.8286 | -1.7037 | -1.7686 | -1.8451 | 0.365 | 1.00 / 1.00 / 1.00 | 4.298 | 4.029 |
| tanh, no penalty | 2 | -1.8905 | -1.6477 | -1.5901 | -1.5376 | 0.497 | 1.00 / 1.00 / 1.00 | 4.298 | 4.029 |
| tanh, no penalty | 3 | -1.6297 | -1.3285 | -1.3190 | -1.4246 | 0.470 | 1.00 / 1.00 / 1.00 | 4.298 | 4.029 |
| tanh, no penalty | 4 | -1.8698 | -1.6248 | -1.6386 | -1.6753 | 0.378 | 1.00 / 1.00 / 1.00 | 4.298 | 4.029 |
| tanh, lowest δ, free readout (λ = 10) | 0 | -0.0525 | -0.0494 | +0.0462 | -0.0241 | 0.877 | 1.00 / 1.00 / 0.99 | 4.279 | 4.027 |
| tanh, lowest δ, free readout (λ = 10) | 1 | -0.0712 | -0.0689 | +0.0627 | -0.0331 | 0.717 | 1.00 / 1.00 / 0.65 | 4.246 | 4.024 |
| tanh, lowest δ, free readout (λ = 10) | 2 | -0.0461 | -0.0485 | +0.0620 | +0.0082 | 0.842 | 1.00 / 1.00 / 0.37 | 4.257 | 4.025 |
| tanh, lowest δ, free readout (λ = 10) | 3 | -0.0493 | -0.0680 | +0.0428 | -0.0130 | 0.919 | 1.00 / 1.00 / 0.86 | 4.284 | 4.027 |
| tanh, lowest δ, free readout (λ = 10) | 4 | -0.0464 | -0.0463 | +0.0609 | +0.0156 | 0.920 | 1.00 / 1.00 / 0.11 | 4.263 | 4.025 |
| tanh, lowest δ, capped readout (λ = 10) | 0 | -0.1383 | -0.0314 | +0.0666 | -0.0584 | 0.682 | 1.00 / 0.97 / 0.68 | 4.125 | 4.012 |
| tanh, lowest δ, capped readout (λ = 10) | 1 | -0.1203 | -0.0357 | +0.0515 | -0.0797 | 0.644 | 1.00 / 0.98 / 0.80 | 4.178 | 4.017 |
| tanh, lowest δ, capped readout (λ = 10) | 2 | -0.1479 | -0.0875 | +0.0079 | -0.1045 | 0.654 | 1.00 / 1.00 / 0.89 | 4.122 | 4.012 |
| tanh, lowest δ, capped readout (λ = 10) | 3 | -0.1461 | -0.0339 | +0.0745 | -0.0731 | 0.671 | 1.00 / 0.98 / 0.66 | 4.122 | 4.012 |
| tanh, lowest δ, capped readout (λ = 10) | 4 | -0.1500 | -0.0721 | +0.0020 | -0.1228 | 0.683 | 1.00 / 1.00 / 0.95 | 4.132 | 4.013 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 0 | -0.0801 | -0.0874 | -0.0607 | -0.0533 | 0.850 | 1.00 / 1.00 / 1.00 | 4.298 | 4.029 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 1 | -0.0756 | -0.0347 | -0.0210 | -0.0480 | 0.873 | 1.00 / 1.00 / 1.00 | 4.303 | 4.029 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 2 | -0.0794 | -0.0724 | -0.0529 | -0.0552 | 0.930 | 1.00 / 1.00 / 1.00 | 4.288 | 4.028 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 3 | -0.0753 | -0.0828 | -0.0468 | -0.0495 | 0.925 | 1.00 / 1.00 / 1.00 | 4.288 | 4.028 |
| tanh, lowest δ with every seed accurate at 200 steps (free, λ = 0.03) | 4 | -0.0790 | -0.0774 | -0.0336 | -0.0632 | 0.746 | 1.00 / 1.00 / 1.00 | 4.289 | 4.028 |
