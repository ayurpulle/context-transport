# M3 verdict

Penalty schedule: short (3000 steps). smoke run at lam = 1 with 10,000 penalty steps and decayed learning rate reached median delta 0.0518; the sweep uses that schedule only if this is under 0.05.

## 1. λ = 0 contracts

Prediction: median δ > 0.3 and the median largest eigenvalue of Q below 1, every seed, both arms (at λ = 0 the capped arm differs only in that the readout norm cannot grow).

| arm | seed | median δ | median largest Q eigenvalue | accuracy | accuracy at 200 steps |
|---|---|---|---|---|---|
| free | 0 | 0.808 | 0.520 | 1.000 | 1.000 |
| capped | 0 | 0.810 | 0.511 | 1.000 | 1.000 |
| free | 1 | 0.846 | 0.741 | 1.000 | 1.000 |
| capped | 1 | 0.846 | 0.745 | 1.000 | 1.000 |
| free | 2 | 0.837 | 0.429 | 1.000 | 1.000 |
| capped | 2 | 0.837 | 0.429 | 1.000 | 1.000 |
| free | 3 | 0.787 | 0.448 | 1.000 | 1.000 |
| capped | 3 | 0.788 | 0.448 | 1.000 | 1.000 |
| free | 4 | 0.836 | 0.644 | 1.000 | 1.000 |
| capped | 4 | 0.838 | 0.634 | 1.000 | 1.000 |

**Holds.**

## 2. Free arm reaches δ ≈ 0

Prediction: for some λ, most seeds (at least 3 of 5) have median δ < 0.05 at accuracy > 99%, loop eigenvalue moduli within 0.05 of 1, and a median loop orthogonality error under 0.05.

Columns after the first two are medians over the five seeds.

| λ | seeds passing | median δ | lowest δ | Q eigenvalues, smallest–largest | loop orthogonality error | accuracy at 200 steps | σ₅₀ (mean) | mean tanh′ | readout norm |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 of 5 | 0.8356 | 0.7874 | 0.02–0.52 | 1.00 | 1.000 | 0.157 | 0.22 | 2.08 |
| 0.01 | 0 of 5 | 0.1160 | 0.1038 | 0.78–0.99 | 0.54 | 1.000 | 0.072 | 0.91 | 5.95 |
| 0.03 | 0 of 5 | 0.0988 | 0.0955 | 0.82–1.00 | 0.54 | 1.000 | 0.060 | 0.92 | 6.58 |
| 0.1 | 0 of 5 | 0.0886 | 0.0833 | 0.83–1.00 | 0.54 | 1.000 | 0.064 | 0.93 | 7.07 |
| 0.3 | 0 of 5 | 0.0777 | 0.0687 | 0.85–1.01 | 0.50 | 0.997 | 0.049 | 0.93 | 7.50 |
| 1 | 0 of 5 | 0.0758 | 0.0712 | 0.86–1.01 | 0.52 | 1.000 | 0.041 | 0.93 | 8.01 |
| 3 | 0 of 5 | 0.0710 | 0.0659 | 0.87–1.01 | 0.55 | 0.343 | 0.000 | 0.93 | 8.31 |
| 10 | 0 of 5 | 0.0637 | 0.0600 | 0.89–1.00 | 0.59 | 0.170 | 0.000 | 0.94 | 8.26 |

**Fails.**

## 3. Lower δ costs robustness

Prediction: Spearman correlation between σ₅₀ and δ over free-arm runs above 0.5.

Spearman correlation: free arm 0.81, capped arm 0.71, all runs 0.30. Of the 40 free-arm runs, 10 were already under 50% at 200 steps with no noise (σ₅₀ = 0), 30 crossed 50% on the grid and 0 never fell under 50%.

**Holds.**

## 4. Capped readout (no prediction)

| λ | seeds passing | median δ | lowest δ | Q eigenvalues, smallest–largest | loop orthogonality error | accuracy at 200 steps | σ₅₀ (mean) | mean tanh′ | readout norm |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 of 5 | 0.8374 | 0.7877 | 0.02–0.51 | 1.00 | 1.000 | 0.158 | 0.22 | 2.08 |
| 0.01 | 0 of 5 | 0.3358 | 0.2424 | 0.29–0.99 | 0.87 | 0.978 | 0.023 | 0.50 | 2.19 |
| 0.03 | 0 of 5 | 0.3985 | 0.3561 | 0.23–0.98 | 0.85 | 0.997 | 0.033 | 0.50 | 2.13 |
| 0.1 | 0 of 5 | 0.3769 | 0.2209 | 0.26–0.96 | 0.83 | 0.879 | 0.017 | 0.56 | 2.19 |
| 0.3 | 0 of 5 | 0.3791 | 0.2246 | 0.33–0.94 | 0.83 | 0.752 | 0.018 | 0.62 | 2.19 |
| 1 | 0 of 5 | 0.3020 | 0.1952 | 0.47–0.91 | 0.82 | 0.444 | 0.004 | 0.72 | 2.19 |
| 3 | 0 of 5 | 0.2325 | 0.1700 | 0.59–0.95 | 0.81 | 0.368 | 0.000 | 0.79 | 2.19 |
| 10 | 0 of 5 | 0.1579 | 0.1338 | 0.72–0.97 | 0.75 | 0.284 | 0.004 | 0.87 | 2.19 |

Lowest median δ at accuracy > 99%: 0.1338 (λ = 10, seed 1, mean tanh′ 0.87).
