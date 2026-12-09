"""Measurements: output Fisher metric, test subspace D, isometry defect, leakage, holonomy.

Notation follows PLAN.md. h is a hidden state, T the state-update Jacobian, W the
readout weight, F(h) = W^T (diag p - p p^T) W the output Fisher pulled back to
states. Every quantity reported here is unchanged by an invertible change of
hidden coordinates h -> A h; tests/test_geometry.py checks that.

Whitening uses a Cholesky factor: for F_D = B^T F B = L L^T the basis V = B L^-T
satisfies V^T F V = I. Any other Fisher-orthonormal basis of D differs from V by
an orthogonal matrix, which changes none of the reported numbers, and Cholesky
has stable gradients where an eigendecomposition does not (F_D has repeated
eigenvalues in the symmetric solutions).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import tasks


# ---------------------------------------------------------------- Fisher metric

def output_cov(logits: torch.Tensor) -> torch.Tensor:
    """diag(p) - p p^T for p = softmax(logits): the Fisher information in logit space."""
    p = torch.softmax(logits, dim=-1)
    return torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)


def fisher(weight: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Output Fisher metric on states, (..., d, d), for logits = weight @ h + b."""
    return weight.T @ output_cov(logits) @ weight


# ---------------------------------------------------------------- test subspace

@dataclass
class Subspace:
    basis: torch.Tensor  # (d, r), orthonormal columns spanning D
    mu: torch.Tensor  # between-state spread in Fisher units, descending
    r: int
    gap: float  # mu[r - 1] / mu[r]; a small gap means r is not well determined


def find_subspace(centroids: torch.Tensor, fishers: torch.Tensor, rel_cutoff: float = 1e-3) -> Subspace:
    """Directions that separate the task states and that the readout can see.

    centroids: (n_states, d) mean hidden state per task state.
    fishers:   (n_states, d, d) Fisher metric at each centroid.

    D is spanned by the eigenvectors of Sigma_B Fbar whose eigenvalue mu exceeds
    rel_cutoff times the largest, with Sigma_B the covariance of the centroids
    and Fbar the mean Fisher. Under h -> A h the matrix Sigma_B Fbar is
    conjugated by A, so mu is unchanged and D maps to A D.
    """
    x = centroids - centroids.mean(dim=0)
    sigma = x.T @ x / centroids.shape[0]
    fbar = fishers.mean(dim=0)
    ev, u = torch.linalg.eigh(fbar)
    half = (u * ev.clamp(min=0).sqrt()) @ u.T
    mu, vecs = torch.linalg.eigh(half @ sigma @ half)
    mu, vecs = mu.flip(0).clamp(min=0), vecs.flip(1)
    r = int((mu > rel_cutoff * mu[0]).sum())
    # sigma @ half @ v is an eigenvector of sigma @ fbar with the same eigenvalue.
    basis = torch.linalg.qr(sigma @ half @ vecs[:, :r]).Q
    floor = torch.finfo(mu.dtype).tiny
    gap = float(mu[r - 1] / mu[r].clamp(min=floor)) if r < len(mu) else float("inf")
    return Subspace(basis=basis, mu=mu, r=r, gap=gap)


def whitened_basis(f: torch.Tensor, basis: torch.Tensor, ridge: float = 0.0) -> torch.Tensor:
    """V = B L^-T with B^T F B = L L^T, so V^T F V = I. f: (..., d, d); returns (..., d, r)."""
    fd = basis.T @ f @ basis
    if ridge:
        fd = fd + ridge * torch.eye(fd.shape[-1], dtype=fd.dtype)
    chol = torch.linalg.cholesky(fd)
    # Solve V L^T = B for V, i.e. L V^T = B^T.
    vt = torch.linalg.solve_triangular(chol, basis.T.expand(*fd.shape[:-2], -1, -1), upper=False)
    return vt.transpose(-1, -2)


# ---------------------------------------------------------------- per-step metrics

def pullback(f: torch.Tensor, f_next: torch.Tensor, t_basis: torch.Tensor, basis: torch.Tensor,
             ridge: float = 0.0) -> torch.Tensor:
    """Q = V^T T^T F' T V: the next state's metric pulled back through T, in a Fisher-orthonormal basis of D.

    f, f_next: (..., d, d) Fisher at the state and at the next state.
    t_basis:   (..., d, r) the Jacobian applied to the basis, T @ B.
    Q = I exactly when T is a Fisher isometry on D.
    """
    fd = basis.T @ f @ basis
    if ridge:
        fd = fd + ridge * torch.eye(fd.shape[-1], dtype=fd.dtype)
    chol = torch.linalg.cholesky(fd)
    m = t_basis.transpose(-1, -2) @ f_next @ t_basis
    half = torch.linalg.solve_triangular(chol, m, upper=False)  # L^-1 M
    return torch.linalg.solve_triangular(chol, half.transpose(-1, -2), upper=False)  # L^-1 M L^-T


def defect(q: torch.Tensor) -> torch.Tensor:
    """Isometry defect delta = ||Q - I||_F / sqrt(r)."""
    r = q.shape[-1]
    eye = torch.eye(r, dtype=q.dtype)
    return ((q - eye) ** 2).sum(dim=(-1, -2)).div(r).sqrt()


def fisher_leakage(f: torch.Tensor, f_next: torch.Tensor, t_basis: torch.Tensor, basis: torch.Tensor,
                   q: torch.Tensor) -> torch.Tensor:
    """Share of the Fisher norm of T V that falls outside D at the next state.

    1 - ||V'^T F' T V||_F^2 / tr Q, with V' a Fisher-orthonormal basis of D at the next state.

    Identically zero when D already spans every direction the readout can see
    (r = rank F), since then nothing visible lies outside D. NaN when T sends D
    to Fisher norm zero (tr Q = 0), as a reset token does.
    """
    v = whitened_basis(f, basis)
    v_next = whitened_basis(f_next, basis)
    inside = v_next.transpose(-1, -2) @ f_next @ t_basis @ (torch.linalg.pinv(basis) @ v)
    total = torch.diagonal(q, dim1=-2, dim2=-1).sum(-1)
    leak = 1 - (inside ** 2).sum(dim=(-1, -2)) / total.clamp(min=1e-300)
    return torch.where(total > 1e-12, leak, torch.full_like(leak, float("nan")))


@torch.no_grad()
def step_metrics(model, basis: torch.Tensor, h: torch.Tensor, tok: torch.Tensor, chunk: int = 4096) -> dict:
    """Defect, eigenvalues of Q, leakage and the smallest Fisher eigenvalue on D for visited (state, token) pairs."""
    out = {"delta": [], "q_eigs": [], "leakage": [], "fisher_min_eig": []}
    weight = model.readout_weight
    for i in range(0, h.shape[0], chunk):
        hc, tc = h[i:i + chunk], tok[i:i + chunk]
        h_next = model.step(hc, tc)
        f, f_next = fisher(weight, model.logits(hc)), fisher(weight, model.logits(h_next))
        t_basis = model.transport(h_next, tc, basis.expand(hc.shape[0], -1, -1))
        q = pullback(f, f_next, t_basis, basis)
        out["delta"].append(defect(q))
        out["q_eigs"].append(torch.linalg.eigvalsh((q + q.transpose(-1, -2)) / 2))
        out["leakage"].append(fisher_leakage(f, f_next, t_basis, basis, q))
        out["fisher_min_eig"].append(torch.linalg.eigvalsh(basis.T @ f @ basis)[:, 0])
    return {k: torch.cat(v) for k, v in out.items()}


def penalty_defect(model, basis: torch.Tensor, h: torch.Tensor, tok: torch.Tensor, h_next: torch.Tensor,
                   ridge: float = 1e-9) -> torch.Tensor:
    """Differentiable defect for the training penalty; the basis is treated as a constant."""
    weight = model.readout_weight
    f, f_next = fisher(weight, model.logits(h)), fisher(weight, model.logits(h_next))
    t_basis = model.transport(h_next, tok, basis.expand(h.shape[0], -1, -1))
    return defect(pullback(f, f_next, t_basis, basis, ridge=ridge))


# ---------------------------------------------------------------- states and centroids

@torch.no_grad()
def collect(model, task: tasks.Task, n_seq: int, length: int, generator: torch.Generator) -> dict:
    """Run the model on random sequences and return every visited transition, flattened.

    h, tok, h_next: the state before a token, the token, the state after it.
    s, s_next: the task state before and after.
    """
    tokens, states = tasks.sample(task, n_seq, length, generator)
    hidden = model.run(tokens)
    start = torch.full((n_seq, 1), task.start, dtype=torch.int64)
    before = torch.cat([start, states[:, :-1]], dim=1)
    d = hidden.shape[-1]
    return {
        "h": hidden[:, :-1].reshape(-1, d),
        "h_next": hidden[:, 1:].reshape(-1, d),
        "tok": tokens.reshape(-1),
        "s": before.reshape(-1),
        "s_next": states.reshape(-1),
        "logits_next": model.logits(hidden[:, 1:]).reshape(n_seq * length, -1),
    }


@torch.no_grad()
def state_centroids(h: torch.Tensor, s: torch.Tensor, n_states: int = tasks.N_STATES) -> dict:
    """Mean hidden state per task state, and how tight the clouds are."""
    cents = torch.stack([h[s == k].mean(dim=0) for k in range(n_states)])
    within = torch.stack([(h[s == k] - cents[k]).pow(2).sum(dim=1).mean() for k in range(n_states)]).mean()
    between = (cents - cents.mean(dim=0)).pow(2).sum(dim=1).mean()
    return {"centroids": cents, "within": float(within), "between": float(between)}


@torch.no_grad()
def model_subspace(model, centroids: torch.Tensor, rel_cutoff: float = 1e-3):
    """Test subspace D, the mean Fisher, and the smallest between-state distance in the mean Fisher norm."""
    fishers = fisher(model.readout_weight, model.logits(centroids))
    sub = find_subspace(centroids, fishers, rel_cutoff)
    fbar = fishers.mean(dim=0)
    diff = centroids.unsqueeze(0) - centroids.unsqueeze(1)
    dist = torch.einsum("abi,ij,abj->ab", diff, fbar, diff).clamp(min=0).sqrt()
    dist = dist + torch.diag(torch.full((centroids.shape[0],), float("inf")))
    return sub, fbar, float(dist.min())


# ---------------------------------------------------------------- holonomy

@torch.no_grad()
def loop_holonomy(model, task: tasks.Task, basis: torch.Tensor, h_base: torch.Tensor, base_state: int,
                  fbar: torch.Tensor, min_between: float, max_len: int = 8, closure_frac: float = 0.1,
                  cap: int = 4096) -> dict:
    """Whitened holonomy of every token word up to max_len that returns the task state to base_state.

    Hol(w) is the product of Jacobians along the states the model actually visits
    from h_base, and the whitened holonomy is V^T F(h_base) Hol(w) V, with V a
    Fisher-orthonormal basis of D at h_base. A loop is used only if the model
    state returns close to h_base: closure gap, in the mean Fisher norm, at most
    closure_frac * min_between. Loops are grouped by the stabiliser element they
    apply (0..3 quarter turns about the marked axis).

    Returns per-loop tensors (hol, turns, gap, used).
    """
    assert task.is_group, "holonomy is grouped by stabiliser element, which needs the cube task"
    f_base = fisher(model.readout_weight, model.logits(h_base))
    v = whitened_basis(f_base, basis)
    left = v.T @ f_base
    table = torch.as_tensor(task.table)
    mul = torch.as_tensor(tasks.LEFT_MUL)
    stab = torch.as_tensor(tasks.STABILISER_TURNS)
    hols, turns, gaps = [], [], []

    def walk(h, m, s, g, depth):
        if depth == max_len:
            return
        hs, ms, ss, gs = [], [], [], []
        for t in range(task.n_tokens):
            tok = torch.full((h.shape[0],), t, dtype=torch.int64)
            h_next = model.step(h, tok)
            hs.append(h_next)
            ms.append(model.transport(h_next, tok, m))
            ss.append(table[s, t])
            gs.append(mul[t, g])
        h, m, s, g = torch.cat(hs), torch.cat(ms), torch.cat(ss), torch.cat(gs)
        loop = s == base_state
        if loop.any():
            delta_h = h[loop] - h_base
            hols.append(left @ m[loop])
            turns.append(stab[base_state, g[loop]])
            gaps.append(torch.einsum("ni,ij,nj->n", delta_h, fbar, delta_h).clamp(min=0).sqrt())
        for i in range(0, h.shape[0], cap):
            walk(h[i:i + cap], m[i:i + cap], s[i:i + cap], g[i:i + cap], depth + 1)

    walk(h_base.unsqueeze(0), v.unsqueeze(0), torch.tensor([base_state]), torch.tensor([0]), 0)
    hol, turn, gap = torch.cat(hols), torch.cat(turns), torch.cat(gaps)
    assert (turn >= 0).all()
    return {"hol": hol, "turns": turn, "gap": gap, "used": gap <= closure_frac * min_between}


def orthogonality_error(h: torch.Tensor) -> torch.Tensor:
    """||H^T H - I||_F / sqrt(r): zero when the whitened holonomy is a Fisher isometry."""
    return defect(h.transpose(-1, -2) @ h)


def rotation_angles(h: torch.Tensor) -> torch.Tensor:
    """Angles of the eigenvalues of h in degrees, sorted ascending, in (-180, 180]."""
    ang = torch.rad2deg(torch.angle(torch.linalg.eigvals(h)))
    ang = torch.where(ang <= -180 + 1e-6, ang + 360, ang)
    return ang.sort(dim=-1).values


def common_metric(hols: torch.Tensor, turns: torch.Tensor, iterations: int = 50) -> dict:
    """Is some metric compatible with every loop's holonomy? Metric-free: no Fisher orthogonality assumed.

    hols: (n, r, r) whitened holonomies of individual loops; turns: (n,) their stabiliser element.

    Starts from G = I and repeatedly replaces G by the average of H^T G H over
    loops, each stabiliser element carrying equal weight. Every iterate is
    positive definite. If the holonomies generate a bounded group, the iteration
    converges to a metric they all preserve; if they do not (some product grows
    without bound), no iterate is preserved. Averaging H^T G H rather than H
    means two isometric loops that disagree with each other do not look like a
    contraction.

    Returns the metric (trace r), its conditioning (min / max eigenvalue) and
    the residual: the root mean square over loops of ||H^T G H - G||_F / ||G||_F.
    """
    r = hols.shape[-1]
    present = [k for k in range(4) if (turns == k).any()]
    weights = torch.zeros(hols.shape[0], dtype=hols.dtype)
    for k in present:
        weights[turns == k] = 1.0 / (len(present) * int((turns == k).sum()))
    g = torch.eye(r, dtype=hols.dtype)
    ht = hols.transpose(-1, -2)
    for _ in range(iterations):
        g = torch.einsum("n,nij->ij", weights, ht @ g @ hols)
        g = (g + g.T) / 2
        g = g * (r / torch.trace(g))
    residual = (ht @ g @ hols - g).pow(2).sum(dim=(-1, -2)).mean().sqrt() / g.pow(2).sum().sqrt()
    ev = torch.linalg.eigvalsh(g)
    return {"metric": g, "conditioning": float(ev[0] / ev[-1]), "residual": float(residual)}


@torch.no_grad()
def summarise_holonomy(loops: dict) -> dict:
    """The two compatibility tests and per-stabiliser-element rotations, from loop_holonomy's output.

    Both tests are made on individual loops. The per-element mean holonomy is
    used only to read off the rotation and to report path dependence.
    """
    hol, turns = loops["hol"][loops["used"]], loops["turns"][loops["used"]]
    r = hol.shape[-1]
    out = {
        "n_loops": int(loops["used"].numel()),
        "n_used": int(loops["used"].sum()),
        "closure_gap_max": float(loops["gap"].max()),
        "elements": {},
    }
    if hol.shape[0] == 0:
        return out
    moduli = torch.linalg.eigvals(hol).abs()
    orth = orthogonality_error(hol)
    out["loop_moduli_min"] = float(moduli.min())
    out["loop_moduli_max"] = float(moduli.max())
    # Fisher metric compatible: each loop's whitened holonomy is orthogonal.
    out["fisher_orthogonality_error_median"] = float(orth.median())
    out["fisher_orthogonality_error_max"] = float(orth.max())
    # Some metric compatible.
    cm = common_metric(hol, turns)
    out["some_metric_residual"] = cm["residual"]
    out["some_metric_conditioning"] = cm["conditioning"]
    for k in range(4):
        hk = hol[turns == k]
        if hk.shape[0] == 0:
            continue
        hbar = hk.mean(dim=0)
        out["elements"][str(k)] = {
            "count": int(hk.shape[0]),
            "path_dependence": float(((hk - hbar) ** 2).sum(dim=(-1, -2)).mean().div(r).sqrt()),
            "angles_deg": rotation_angles(hbar).tolist(),
            "moduli": torch.linalg.eigvals(hbar).abs().sort().values.tolist(),
        }
    out["all_elements_seen"] = len(out["elements"]) == 4
    return out
