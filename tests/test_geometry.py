import math

import pytest
import torch

from ctxtransport import geometry as geo


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def _kl(logits_p, logits_q):
    lp, lq = torch.log_softmax(logits_p, -1), torch.log_softmax(logits_q, -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def test_fisher_is_the_hessian_of_kl():
    g = _gen()
    w, b, h = torch.randn(6, 5, generator=g), torch.randn(6, generator=g), torch.randn(5, generator=g)
    hess = torch.autograd.functional.hessian(lambda e: _kl(w @ h + b, w @ (h + e) + b), torch.zeros(5))
    assert torch.allclose(geo.fisher(w, w @ h + b), hess, atol=1e-12)


def test_fisher_has_rank_at_most_outputs_minus_one():
    g = _gen(1)
    w, h = torch.randn(6, 32, generator=g), torch.randn(32, generator=g)
    ev = torch.linalg.eigvalsh(geo.fisher(w, w @ h))
    assert (ev > 1e-12 * ev[-1]).sum() == 5


def _random_problem(seed, d=8, n_states=6):
    g = _gen(seed)
    w = torch.randn(6, d, generator=g)
    cents = torch.randn(n_states, d, generator=g)
    a = torch.randn(d, d, generator=g) + 2 * torch.eye(d)
    return w, cents, a


def test_subspace_cutoff_is_coordinate_invariant():
    w, cents, a = _random_problem(2)
    sub = geo.find_subspace(cents, geo.fisher(w, cents @ w.T))
    # Six centroids span 5 dimensions and the Fisher has rank 5, so r = 5 in d = 8.
    assert sub.r == 5 and sub.gap > 1e6
    w2, cents2 = w @ torch.linalg.inv(a), cents @ a.T
    sub2 = geo.find_subspace(cents2, geo.fisher(w2, cents2 @ w2.T))
    assert sub2.r == 5
    assert torch.allclose(sub.mu[:5], sub2.mu[:5], rtol=1e-8)
    # D maps to A D: projecting A B onto the new basis loses nothing.
    mapped = a @ sub.basis
    residual = mapped - sub2.basis @ (sub2.basis.T @ mapped)
    assert residual.abs().max() < 1e-8


def test_subspace_ignores_directions_the_readout_cannot_see():
    g = _gen(3)
    w = torch.cat([torch.randn(6, 3, generator=g), torch.zeros(6, 5)], dim=1)
    cents = torch.randn(6, 8, generator=g)  # spread in all 8 dimensions, 5 of them invisible
    sub = geo.find_subspace(cents, geo.fisher(w, cents @ w.T))
    assert sub.r == 3
    f = geo.fisher(w, cents[0] @ w.T)
    assert torch.linalg.eigvalsh(sub.basis.T @ f @ sub.basis)[0] > 1e-6


def test_whitened_basis_is_fisher_orthonormal():
    w, cents, _ = _random_problem(4)
    sub = geo.find_subspace(cents, geo.fisher(w, cents @ w.T))
    f = geo.fisher(w, cents @ w.T)  # batched
    v = geo.whitened_basis(f, sub.basis)
    eye = torch.eye(sub.r).expand(6, -1, -1)
    assert torch.allclose(v.transpose(-1, -2) @ f @ v, eye, atol=1e-10)


def test_defect_and_leakage_are_coordinate_invariant():
    w, cents, a = _random_problem(5)
    g = _gen(6)
    t = torch.randn(8, 8, generator=g)
    h, h_next = cents[0], cents[1]
    # A 3-dimensional D inside a rank-5 Fisher, so that leakage is not identically zero.
    basis = torch.linalg.qr(torch.randn(8, 3, generator=g)).Q

    def measure(w_, h_, hn_, t_, basis_):
        f, fn = geo.fisher(w_, w_ @ h_), geo.fisher(w_, w_ @ hn_)
        q = geo.pullback(f, fn, t_ @ basis_, basis_)
        return geo.defect(q), geo.fisher_leakage(f, fn, t_ @ basis_, basis_, q), torch.linalg.eigvalsh(q)

    d1, l1, e1 = measure(w, h, h_next, t, basis)
    a_inv = torch.linalg.inv(a)
    basis2 = torch.linalg.qr(a @ basis).Q
    d2, l2, e2 = measure(w @ a_inv, a @ h, a @ h_next, a @ t @ a_inv, basis2)
    assert d1 > 0.1  # a generic map is far from an isometry, so this is not 0 = 0
    assert 0.01 < l1 < 0.99
    assert torch.allclose(d1, d2, rtol=1e-8)
    assert torch.allclose(l1, l2, rtol=1e-8)
    assert torch.allclose(e1, e2, rtol=1e-8)


def test_defect_is_one_when_the_map_forgets_the_state():
    w, cents, _ = _random_problem(7)
    sub = geo.find_subspace(cents, geo.fisher(w, cents @ w.T))
    f = geo.fisher(w, w @ cents[0])
    q = geo.pullback(f, f, torch.zeros(8, sub.r), sub.basis)
    assert geo.defect(q) == pytest.approx(1.0)


def test_q_is_the_ratio_of_kl_after_and_before_a_step():
    """Q's diagonal is what a small perturbation's KL is multiplied by across one nonlinear step."""
    g = _gen(8)
    d = 6
    m, bias = 0.7 * torch.randn(d, d, generator=g), 0.1 * torch.randn(d, generator=g)
    w, h = torch.randn(6, d, generator=g), 0.5 * torch.randn(d, generator=g)
    phi = lambda x: torch.tanh(m @ x + bias)
    h_next = phi(h)
    t = (1 - h_next ** 2).unsqueeze(-1) * m
    basis = torch.linalg.qr(torch.randn(d, 3, generator=g)).Q
    f, f_next = geo.fisher(w, w @ h), geo.fisher(w, w @ h_next)
    q = geo.pullback(f, f_next, t @ basis, basis)
    v = geo.whitened_basis(f, basis)
    eps = 1e-4
    for i in range(3):
        before = _kl(w @ h, w @ (h + eps * v[:, i]))
        after = _kl(w @ h_next, w @ phi(h + eps * v[:, i]))
        assert before == pytest.approx(0.5 * eps ** 2, rel=1e-3)  # unit Fisher norm
        assert after / before == pytest.approx(float(q[i, i]), rel=1e-3)


def test_leakage_is_zero_when_d_spans_everything_the_readout_sees():
    w, cents, _ = _random_problem(11)
    g = _gen(12)
    sub = geo.find_subspace(cents, geo.fisher(w, cents @ w.T), rel_cutoff=1e-9)
    assert sub.r == 5  # equals the Fisher's rank
    t = torch.randn(8, 8, generator=g)
    f, fn = geo.fisher(w, w @ cents[0]), geo.fisher(w, w @ cents[1])
    q = geo.pullback(f, fn, t @ sub.basis, sub.basis)
    assert abs(geo.fisher_leakage(f, fn, t @ sub.basis, sub.basis, q)) < 1e-9


def test_leakage_is_nan_when_the_map_forgets_the_state():
    w, cents, _ = _random_problem(7)
    basis = torch.eye(8)[:, :3]
    f = geo.fisher(w, w @ cents[0])
    q = geo.pullback(f, f, torch.zeros(8, 3), basis)
    assert torch.isnan(geo.fisher_leakage(f, f, torch.zeros(8, 3), basis, q))


def test_leakage_is_zero_when_d_maps_to_d():
    g = _gen(9)
    w = torch.randn(6, 5, generator=g)
    basis = torch.eye(5)[:, :3]
    t = torch.zeros(5, 5)
    t[:3, :3] = torch.randn(3, 3, generator=g)
    t[3:, 3:] = torch.randn(2, 2, generator=g)
    h, hn = torch.randn(5, generator=g), torch.randn(5, generator=g)
    f, fn = geo.fisher(w, w @ h), geo.fisher(w, w @ hn)
    q = geo.pullback(f, fn, t @ basis, basis)
    assert abs(geo.fisher_leakage(f, fn, t @ basis, basis, q)) < 1e-10


def _draft_whitened_holonomy(f, hol, basis):
    """The 7 Dec draft's formula, which projects with the Euclidean B^T."""
    lam, u = torch.linalg.eigh(basis.T @ f @ basis)
    return torch.diag(lam.sqrt()) @ u.T @ basis.T @ hol @ basis @ u @ torch.diag(lam.rsqrt())


def test_fisher_projected_holonomy_is_invariant_under_leakage_and_the_draft_formula_is_not():
    g = _gen(10)
    d = 4
    w, h = torch.randn(6, d, generator=g), torch.randn(d, generator=g)
    hol = torch.eye(d)
    hol[:2, :2] = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    hol[3, :3] = torch.tensor([0.4, -0.2, 0.1])  # sends D partly out of D
    basis = torch.eye(d)[:, :3]
    a = torch.randn(d, d, generator=g) + 2 * torch.eye(d)
    a_inv = torch.linalg.inv(a)

    def eigs(w_, h_, hol_, basis_, formula):
        f = geo.fisher(w_, w_ @ h_)
        if formula == "plan":
            v = geo.whitened_basis(f, basis_)
            m = v.T @ f @ hol_ @ v
        else:
            m = _draft_whitened_holonomy(f, hol_, basis_)
        ev = torch.linalg.eigvals(m)
        return ev[torch.argsort(ev.real + 10 * ev.imag)]

    basis2 = torch.linalg.qr(a @ basis).Q
    args1, args2 = (w, h, hol, basis), (w @ a_inv, a @ h, a @ hol @ a_inv, basis2)
    assert (eigs(*args1, "plan") - eigs(*args2, "plan")).abs().max() < 1e-9
    assert (eigs(*args1, "draft") - eigs(*args2, "draft")).abs().max() > 1e-3


def _rot(theta):
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s], [s, c]])


def test_common_metric_accepts_a_conjugated_rotation_group():
    s = torch.tensor([[1.0, 0.6], [-0.2, 1.5]])
    hols = torch.stack([s @ _rot(k * math.pi / 2) @ torch.linalg.inv(s) for k in range(4)])
    cm = geo.common_metric(hols, torch.arange(4))
    assert cm["residual"] < 1e-10 and cm["conditioning"] > 0.05
    # ...although none of them is orthogonal in the given coordinates.
    assert geo.orthogonality_error(hols[1]) > 0.05


def test_common_metric_is_not_fooled_by_unequal_loop_counts():
    s = torch.tensor([[1.0, 0.6], [-0.2, 1.5]])
    counts = [1, 7, 2, 30]
    hols = torch.stack([s @ _rot(k * math.pi / 2) @ torch.linalg.inv(s) for k in range(4) for _ in range(counts[k])])
    turns = torch.tensor([k for k in range(4) for _ in range(counts[k])])
    assert geo.common_metric(hols, turns)["residual"] < 1e-10


def test_common_metric_accepts_isometric_loops_that_disagree_with_each_other():
    """Two loops with the same stabiliser element and different rotations: path dependence, not contraction."""
    hols = torch.stack([torch.eye(2), _rot(math.radians(40)), _rot(math.pi / 2), _rot(math.pi), _rot(-math.pi / 2)])
    turns = torch.tensor([0, 0, 1, 2, 3])
    cm = geo.common_metric(hols, turns)
    assert cm["residual"] < 1e-10
    # Averaging the holonomies themselves would have shown a spurious contraction.
    assert torch.linalg.eigvals(hols[:2].mean(dim=0)).abs().max() < 0.95


def test_common_metric_rejects_maps_that_each_have_unit_moduli_but_share_no_metric():
    p = torch.diag(torch.tensor([3.0, 1 / 3.0]))
    e1, e2 = _rot(1.0), p @ _rot(1.0) @ torch.linalg.inv(p)
    for e in (e1, e2):
        assert torch.allclose(torch.linalg.eigvals(e).abs(), torch.ones(2))
    assert torch.linalg.eigvals(e1 @ e2).abs().max() > 2  # the group they generate is unbounded
    cm = geo.common_metric(torch.stack([torch.eye(2), e1, e2, e1 @ e2]), torch.arange(4))
    assert cm["residual"] > 0.05


def test_common_metric_rejects_a_contraction():
    hols = torch.stack([torch.eye(2), 0.8 * _rot(math.pi / 2), 0.64 * _rot(math.pi), 0.512 * _rot(-math.pi / 2)])
    assert geo.common_metric(hols, torch.arange(4))["residual"] > 0.05


def test_rotation_angles():
    h = torch.zeros(3, 3)
    h[:2, :2] = _rot(math.pi / 2)
    h[2, 2] = 1.0
    assert torch.allclose(geo.rotation_angles(h), torch.tensor([-90.0, 0.0, 90.0]), atol=1e-9)
    assert torch.allclose(geo.rotation_angles(-torch.eye(2)), torch.tensor([180.0, 180.0]), atol=1e-9)


def test_trained_organism_jacobians_match_autograd():
    from ctxtransport.organisms import OrthRNN, TanhRNN

    for cls in (OrthRNN, TanhRNN):
        model = cls(n_tokens=6, d=7, seed=0)
        g = _gen(13)
        h, tok = 0.5 * torch.randn(4, 7, generator=g), torch.tensor([0, 3, 5, 2])
        h_next = model.step(h, tok)
        m = torch.randn(4, 7, 3, generator=g)
        for i in range(4):
            auto = torch.autograd.functional.jacobian(lambda x: model.step(x[None], tok[i:i + 1])[0], h[i])
            assert torch.allclose(model.jacobian(h_next, tok)[i], auto, atol=1e-10)
            assert torch.allclose(model.transport(h_next, tok, m)[i], auto @ m[i], atol=1e-10)


def test_orth_rnn_transitions_are_rotations():
    from ctxtransport.organisms import OrthRNN

    w = OrthRNN(n_tokens=6, d=9, seed=1).transitions()
    assert torch.allclose(w @ w.transpose(-1, -2), torch.eye(9).expand(6, -1, -1), atol=1e-10)
