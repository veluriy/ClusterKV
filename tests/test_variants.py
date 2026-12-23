"""CPU tests of clusterkv.variants against brute-force definitions."""

import math

import torch

from clusterkv import variants


def test_rem_cgf_branches_and_continuity() -> None:
    log_n = torch.tensor([math.log(16.0)])
    small, edge, large = torch.tensor([1.0]), 2 * log_n, torch.tensor([20.0])
    assert torch.allclose(variants.rem_cgf(small, log_n), small / 2)
    assert torch.allclose(variants.rem_cgf(edge, log_n), edge / 2)  # both branches meet at v = 2 log n
    assert torch.allclose(variants.rem_cgf(large, log_n), (2 * large * log_n).sqrt() - log_n)
    assert variants.rem_cgf(large, log_n) < large / 2
    assert variants.rem_cgf(large, torch.tensor([0.0])) == 0  # one key: no correction


def test_member_sums_and_moments_match_loops() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 50, 8)
    labels = torch.randint(0, 6, (2, 50))
    labels[:, :2] = 5  # cluster 4 may be empty, 5 is not
    labels[labels == 4] = 3
    counts, sums, squares = variants.member_sums(x, labels, 6)
    mean, var = variants.moments(counts, sums, squares)
    for h in range(2):
        for c in range(6):
            rows = x[h, labels[h] == c]
            assert counts[h, c] == len(rows)
            if len(rows):
                assert torch.allclose(mean[h, c], rows.mean(0), atol=1e-5)
                assert torch.allclose(var[h, c], rows.var(0, unbiased=False), atol=1e-5)
            else:
                assert torch.all(mean[h, c] == 0) and torch.all(var[h, c] == 0)


def test_variance_score_is_gaussian_log_mean_exp() -> None:
    torch.manual_seed(1)
    d, scale = 16, 0.25
    q = torch.randn(1, 1, d)
    centroids, variance = torch.randn(1, 3, d), torch.rand(1, 3, d)
    score = variants.variance_score(q, centroids, variance, scale)[0, 0]
    # Monte Carlo: log E exp(scale q.k) for k ~ N(mu, diag(var))
    keys = centroids[0, :, None, :] + variance[0, :, None, :].sqrt() * torch.randn(3, 200000, d)
    estimate = torch.logsumexp(scale * keys @ q[0, 0], dim=-1) - math.log(200000)
    assert torch.allclose(score, estimate, atol=0.02)


def test_merged_slot_bias() -> None:
    torch.manual_seed(2)
    q = torch.randn(2, 3, 4)
    counts = torch.tensor([[4.0, 0.0, 1.0], [2.0, 9.0, 3.0]])
    variance = torch.rand(2, 3, 4)
    plain = variants.merged_slot_bias(q, counts, variance, 0.0, 0.5)
    assert torch.equal(plain[0, :, 0], torch.full((3,), math.log(4.0)))
    assert torch.all(torch.isinf(plain[0, :, 1]))
    with_var = variants.merged_slot_bias(q, counts, variance, 1.0, 0.5)
    v = variants.variance_term(q, variance, 0.5)
    expected = counts.log()[:, None, :] + variants.rem_cgf(v, counts.clamp_min(1).log()[:, None, :])
    finite = counts[:, None, :].expand_as(v) > 0
    assert torch.allclose(with_var[finite], expected[finite])
    assert torch.equal(with_var[0, :, 2], plain[0, :, 2])  # one key: R = 0


def test_replacement_log_mass_single_key_is_exact() -> None:
    torch.manual_seed(3)
    q, keys = torch.randn(1, 2, 8), torch.randn(1, 3, 8)
    counts = torch.tensor([[1.0, 1.0, 0.0]])
    mass = variants.replacement_log_mass(q, counts, keys, torch.zeros_like(keys), 0.3)
    assert torch.allclose(mass[..., :2], 0.3 * q @ keys[:, :2].transpose(1, 2))
    assert torch.all(torch.isinf(mass[..., 2]))
