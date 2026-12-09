"""Organisms: recurrent models with a state update, its Jacobian, and a linear readout.

Every organism exposes the same interface, so the geometry code never looks inside:

    step(h, tok)            next state                      (n, d), (n,) -> (n, d)
    jacobian(h_next, tok)   d(next state) / d(state)        -> (n, d, d)
    transport(h_next, tok, m)   jacobian @ m                -> (n, d, k)
    logits(h)               readout                         -> (n, n_outputs)
    readout_weight          W in logits = W h + b           (n_outputs, d)
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from . import tasks


class Organism(nn.Module):
    d: int
    n_tokens: int

    def initial_state(self, batch: int) -> torch.Tensor:
        raise NotImplementedError

    def step(self, h: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def jacobian(self, h_next: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def transport(self, h_next: torch.Tensor, tok: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return self.jacobian(h_next, tok) @ m

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def readout_weight(self) -> torch.Tensor:
        raise NotImplementedError

    @contextmanager
    def cached(self):
        """Compute derived weights once for everything inside the block. A no-op unless overridden."""
        yield

    def run(self, tokens: torch.Tensor, noise=None) -> torch.Tensor:
        """States along token sequences: (batch, length + 1, d), starting with the initial state.

        noise, if given, is called with the batch size and its result is added after every step.
        """
        batch, length = tokens.shape
        h = self.initial_state(batch)
        states = [h]
        for t in range(length):
            h = self.step(h, tokens[:, t])
            if noise is not None:
                h = h + noise(batch)
            states.append(h)
        return torch.stack(states, dim=1)


class HandBuilt(Organism):
    """Linear organism h' = T_x h with logits W h. Exact by construction for the cube task."""

    def __init__(self, transitions: torch.Tensor, weight: torch.Tensor, h0: torch.Tensor):
        super().__init__()
        self.register_buffer("trans", transitions)
        self.register_buffer("weight", weight)
        self.register_buffer("h0", h0)
        self.n_tokens, self.d = transitions.shape[0], transitions.shape[1]

    @classmethod
    def cube(cls, beta: float) -> "HandBuilt":
        """State is the marked face's normal in R^3; logits_y = beta <n_y, h>."""
        return cls(
            torch.as_tensor(tasks.GENERATORS, dtype=torch.get_default_dtype()),
            beta * torch.as_tensor(tasks.NORMALS, dtype=torch.get_default_dtype()),
            torch.as_tensor(tasks.NORMALS[tasks.START], dtype=torch.get_default_dtype()),
        )

    @classmethod
    def cube_simplex(cls, beta: float, beta_axis: float, axis_scale: float = 1.0) -> "HandBuilt":
        """The 5-dimensional exact solution, 2 + rho_3: the state also carries which axis the face lies on.

        The six face-indicator vectors carry the permutation representation
        1 + 2 + rho_3 of the cube group. rho_3 is spanned by the face normals;
        the 2 is spanned by functions of the axis alone that sum to zero. The
        state for face s is (axis_scale * E^T e_s, n_s) and the readout weight
        is [beta_axis * E, beta * N]. axis_scale shrinks the axis part of the
        states and leaves the readout alone, so it lowers how far apart the
        states are along those two directions in Fisher units.
        """
        dtype = torch.get_default_dtype()
        normals = torch.as_tensor(tasks.NORMALS, dtype=dtype)  # (6, 3), columns span rho_3
        axis = torch.zeros(6, 3, dtype=dtype)
        axis[torch.arange(6), torch.arange(6) // 2] = 1.0  # which axis each face lies on
        e = torch.linalg.qr(axis - axis.mean(dim=1, keepdim=True)).Q[:, :2]  # (6, 2), spans the 2
        table = tasks.cube_task().table
        trans = torch.zeros(6, 5, 5, dtype=dtype)
        for t in range(6):
            perm = torch.zeros(6, 6, dtype=dtype)
            perm[torch.as_tensor(table[:, t]), torch.arange(6)] = 1.0  # face s -> face table[s, t]
            trans[t, :2, :2] = e.T @ perm @ e
            trans[t, 2:, 2:] = torch.as_tensor(tasks.GENERATORS[t], dtype=dtype)
        weight = torch.cat([beta_axis * e, beta * normals], dim=1)
        h0 = torch.cat([axis_scale * e[tasks.START], normals[tasks.START]])
        return cls(trans, weight, h0)

    def conjugate_dynamics(self, s: torch.Tensor) -> "HandBuilt":
        """Sanity break: dynamics S T S^-1 from S h0, readout unchanged. Not the same function."""
        s_inv = torch.linalg.inv(s)
        return HandBuilt(s @ self.trans @ s_inv, self.weight.clone(), s @ self.h0)

    def embed(self, d: int, seed: int) -> "HandBuilt":
        """Same function in R^d: the extra dimensions rotate at random and the readout ignores them."""
        rng = np.random.default_rng(seed)
        k, extra = self.d, d - self.d
        trans = torch.zeros(self.n_tokens, d, d)
        trans[:, :k, :k] = self.trans
        for t in range(self.n_tokens):
            q, _ = np.linalg.qr(rng.standard_normal((extra, extra)))
            trans[t, k:, k:] = torch.as_tensor(q)
        weight = torch.cat([self.weight, torch.zeros(self.weight.shape[0], extra)], dim=1)
        h0 = torch.cat([self.h0, torch.as_tensor(rng.standard_normal(extra))])
        return HandBuilt(trans, weight, h0)

    def transitions(self) -> torch.Tensor:
        return self.trans

    def initial_state(self, batch):
        return self.h0.expand(batch, -1)

    def step(self, h, tok):
        return torch.einsum("nij,nj->ni", self.trans[tok], h)

    def jacobian(self, h_next, tok):
        return self.trans[tok]

    def logits(self, h):
        return h @ self.weight.T

    @property
    def readout_weight(self):
        return self.weight


class Reparameterised(Organism):
    """The same function in hidden coordinates g = A h. Used to test coordinate invariance."""

    def __init__(self, inner: Organism, a: torch.Tensor):
        super().__init__()
        self.inner = inner
        self.register_buffer("a", a)
        self.register_buffer("a_inv", torch.linalg.inv(a))
        self.n_tokens, self.d = inner.n_tokens, inner.d

    def initial_state(self, batch):
        return self.inner.initial_state(batch) @ self.a.T

    def step(self, h, tok):
        return self.inner.step(h @ self.a_inv.T, tok) @ self.a.T

    def jacobian(self, h_next, tok):
        return self.a @ self.inner.jacobian(h_next @ self.a_inv.T, tok) @ self.a_inv

    def logits(self, h):
        return self.inner.logits(h @ self.a_inv.T)

    @property
    def readout_weight(self):
        return self.inner.readout_weight @ self.a_inv


class _Trained(Organism):
    """Shared by the trained organisms: per-token transition matrices and a free linear readout."""

    def __init__(self, n_tokens: int, d: int, n_outputs: int = tasks.N_STATES):
        super().__init__()
        self.n_tokens, self.d = n_tokens, d
        self.out = nn.Linear(d, n_outputs)
        self._cache = None

    def transitions(self) -> torch.Tensor:
        raise NotImplementedError

    def _w(self) -> torch.Tensor:
        return self._cache if self._cache is not None else self.transitions()

    @contextmanager
    def cached(self):
        self._cache = self.transitions()
        try:
            yield
        finally:
            self._cache = None

    def initial_state(self, batch):
        return self.h0.expand(batch, -1)

    def logits(self, h):
        return self.out(h)

    @property
    def readout_weight(self):
        return self.out.weight


class OrthRNN(_Trained):
    """h' = W_x h with every W_x a rotation: W_x = exp(A_x - A_x^T). The start state is fixed, not learned."""

    def __init__(self, n_tokens: int, d: int = 32, seed: int = 0):
        torch.manual_seed(seed)
        super().__init__(n_tokens, d)
        self.skew = nn.Parameter(torch.randn(n_tokens, d, d) / d ** 0.5)
        self.register_buffer("h0", torch.randn(d) / d ** 0.5)

    def transitions(self):
        return torch.linalg.matrix_exp(self.skew - self.skew.transpose(-1, -2))

    def step(self, h, tok):
        return torch.einsum("nij,nj->ni", self._w()[tok], h)

    def jacobian(self, h_next, tok):
        return self._w()[tok]


class TanhRNN(_Trained):
    """h' = tanh(W_x h + b_x) with unconstrained W_x, b_x and a learned start state."""

    def __init__(self, n_tokens: int, d: int = 32, seed: int = 0):
        torch.manual_seed(seed)
        super().__init__(n_tokens, d)
        self.weight = nn.Parameter(torch.stack([torch.linalg.qr(torch.randn(d, d)).Q for _ in range(n_tokens)]))
        self.bias = nn.Parameter(torch.zeros(n_tokens, d))
        self.h0 = nn.Parameter(0.5 * torch.randn(d))

    def transitions(self):
        return self.weight

    def step(self, h, tok):
        return torch.tanh(torch.einsum("nij,nj->ni", self._w()[tok], h) + self.bias[tok])

    def jacobian(self, h_next, tok):
        return (1 - h_next ** 2).unsqueeze(-1) * self._w()[tok]

    def transport(self, h_next, tok, m):
        return (1 - h_next ** 2).unsqueeze(-1) * (self._w()[tok] @ m)
