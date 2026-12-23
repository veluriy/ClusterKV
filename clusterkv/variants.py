"""Math shared by the ablation options added for YUI-KV (see YUI_KV_CHANGES.md).

All three options start from ClusterKV's clusters of the prefill keys and use the per-cluster statistics below:

- variance score: the cluster score q . mu_c / sqrt(d) + (1 / 2d) sum_j q_j^2 sigma_cj^2 (the Gaussian estimate of
  log mean_k exp(q . k / sqrt(d)) over the keys of the cluster, with a diagonal covariance);
- merge: every cluster becomes one slot (mean key, mean value) whose logit gets log |c|, plus, with the variance
  weight lambda > 0, the variance term capped by the random-energy-model bound R (``rem_cgf``);
- replacement (Multipole Attention): the keys that the selection drops stay in the softmax as one term per cluster,
  |c_rest| exp(q . mu_rest / sqrt(d)) on the mean value of the dropped keys, plus v / 2 with the variance.

Shapes: H heads (query or key-value heads), m clusters, n keys, d head dimension. Statistics are float32.
"""

import torch
from torch import Tensor


def rem_cgf(variance: Tensor, log_size: Tensor) -> Tensor:
    """R(v, log n): v / 2 for v <= 2 log n, sqrt(2 v log n) - log n above it, 0 for clusters of one key or none.

    The log-mean-exp of n independent Gaussian logits of variance v at large n (random energy model): below the
    freezing point the mean is e^{v/2}, above it the sum is dominated by its maximum, about sqrt(2 v log n).
    """
    v = variance.clamp_min(0)
    positive = log_size > 0
    safe_v = torch.where(positive, v, torch.zeros_like(v))
    safe_log = log_size.clamp_min(0)
    rem = torch.where(safe_v <= 2 * safe_log, 0.5 * safe_v, (2 * safe_v * safe_log).sqrt() - safe_log)
    return torch.where(positive, rem, torch.zeros_like(rem))


def member_sums(x: Tensor, labels: Tensor, num_clusters: int) -> tuple[Tensor, Tensor, Tensor]:
    """Per-cluster count (H, m), sum (H, m, d) and sum of squares (H, m, d) of the rows x (H, n, d) by labels (H, n)."""
    heads, _, dim = x.shape
    index = labels.long()
    counts = torch.zeros(heads, num_clusters, dtype=torch.float32, device=x.device)
    counts.scatter_add_(1, index, torch.ones_like(index, dtype=torch.float32))
    sums = torch.zeros(heads, num_clusters, dim, dtype=torch.float32, device=x.device)
    squares = torch.zeros_like(sums)
    expanded = index[..., None].expand(-1, -1, dim)
    xf = x.float()
    sums.scatter_add_(1, expanded, xf)
    squares.scatter_add_(1, expanded, xf.square())
    return counts, sums, squares


def moments(counts: Tensor, sums: Tensor, squares: Tensor) -> tuple[Tensor, Tensor]:
    """Mean and per-dimension population variance (clamped at 0) from ``member_sums``; zeros for empty clusters."""
    n = counts.clamp_min(1)[..., None]
    mean = sums / n
    variance = (squares / n - mean.square()).clamp_min(0)
    return mean, variance


def variance_term(q: Tensor, variance: Tensor, scale: float) -> Tensor:
    """v_c(q) = scale^2 sum_j q_j^2 sigma_cj^2 for queries q (H, T, d) and variances (H, m, d) -> (H, T, m).

    With scale = 1 / sqrt(d) this is the variance of the logit q . k / sqrt(d) over the keys of the cluster.
    """
    return torch.matmul(q.float().square(), variance.transpose(-1, -2)) * scale**2


def variance_score(q: Tensor, centroids: Tensor, variance: Tensor, scale: float) -> Tensor:
    """q . mu_c * scale + v_c(q) / 2 for queries (H, T, d), centroids and variances (H, m, d) -> (H, T, m)."""
    mean = torch.matmul(q.float(), centroids.float().transpose(-1, -2)) * scale
    return mean + 0.5 * variance_term(q, variance, scale)


def merged_slot_bias(q: Tensor, counts: Tensor, variance: Tensor | None, weight: float, scale: float) -> Tensor:
    """Logit bias of merged slots: log |c| + R(lambda v_c(q), log |c|), -inf for empty clusters -> (H, T, m).

    counts (H, m); with weight (lambda) 0 or no variance only log |c| is added (it does not depend on q).
    """
    log_size = torch.where(counts > 0, counts.clamp_min(1).log(), torch.full_like(counts, float('-inf')))
    bias = log_size[:, None, :].expand(-1, q.shape[-2], -1)
    if weight == 0 or variance is None:
        return bias
    v = weight * variance_term(q, variance, scale)
    return bias + rem_cgf(v, log_size.clamp_min(0)[:, None, :])


def replacement_log_mass(
    q: Tensor, counts: Tensor, means: Tensor, variance: Tensor | None, scale: float
) -> Tensor:
    """Log of the replacement mass of the dropped keys of every cluster: log |c_rest| + q . mu_rest * scale (+ v / 2).

    q (H, T, d); counts (H, m) of dropped keys; means and variances (H, m, d) of the dropped keys -> (H, T, m), with
    -inf where a cluster has no dropped key. ``variance`` None is Multipole's first-order replacement.
    """
    log_mass = torch.matmul(q.float(), means.transpose(-1, -2)) * scale
    if variance is not None:
        log_mass = log_mass + 0.5 * variance_term(q, variance, scale)
    log_count = torch.where(counts > 0, counts.clamp_min(1).log(), torch.full_like(counts, float('-inf')))
    return log_mass + log_count[:, None, :]
