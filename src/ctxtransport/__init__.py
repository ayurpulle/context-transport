"""Model organism: metric-compatible context transport. See PLAN.md."""

import torch

# Whitening by small Fisher eigenvalues needs double precision everywhere.
torch.set_default_dtype(torch.float64)
