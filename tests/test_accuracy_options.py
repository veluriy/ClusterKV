"""CPU tests of the YUI-KV options of the accuracy path (accuracy/cluster_attention.py): cluster statistics, the
replacement and the merged slots, against dense attention in cases where the approximation is exact."""

import math

import pytest
import torch

from accuracy import cluster_attention as ca

KV_HEADS, GROUPS, DIM, NLIST = 2, 2, 16, 6
HEADS = KV_HEADS * GROUPS


def upstream_metadata(labels: torch.Tensor, nlist: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cluster_key_indices (kv heads) and cluster_key_ptr (repeated to query heads), as build_cluster makes them."""
    ptrs, indices = [], []
    for h in range(labels.shape[0]):
        ptr, idx = torch.where(labels[h] == torch.arange(nlist)[:, None])
        ptrs.append(ptr.to(torch.int16))
        indices.append(idx)
    return torch.stack(indices), ca.repeat_metadata(torch.stack(ptrs), GROUPS)


def clustered(n: int, seed: int, identical: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Labels (kv heads, n) using every cluster, and keys / values (kv heads, n, d); with ``identical`` every
    cluster's keys and values are one vector each."""
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, NLIST, (KV_HEADS, n), generator=gen)
    labels[:, :NLIST] = torch.arange(NLIST)
    if identical:
        centers = torch.randn(KV_HEADS, NLIST, DIM, generator=gen)
        values = torch.randn(KV_HEADS, NLIST, DIM, generator=gen)
        pick = labels[..., None].expand(-1, -1, DIM)
        return labels, centers.gather(1, pick), values.gather(1, pick)
    return labels, torch.randn(KV_HEADS, n, DIM, generator=gen), torch.randn(KV_HEADS, n, DIM, generator=gen)


def test_cluster_stats_labels_and_moments() -> None:
    labels, keys, values = clustered(40, 0, identical=False)
    indices, ptr = upstream_metadata(labels, NLIST)
    stats = ca.ClusterStats(keys, values, indices, ptr, NLIST)
    assert torch.equal(stats.labels, labels)
    for h in range(KV_HEADS):
        for c in range(NLIST):
            members = labels[h] == c
            assert stats.counts[h, c] == members.sum()
            assert torch.allclose(stats.key_sum[h, c], keys[h, members].sum(0), atol=1e-5)
            assert torch.allclose(stats.value_sum[h, c], values[h, members].sum(0), atol=1e-5)
    variance = stats.head_variance(HEADS)
    assert variance.shape == (HEADS, NLIST, DIM)
    assert torch.allclose(variance[GROUPS, 0], keys[1, labels[1] == 0].var(0, unbiased=False), atol=1e-5)


@pytest.mark.parametrize('mode', ['mp', 'mpvar'])
def test_replacement_is_exact_for_identical_keys(mode: str) -> None:
    """Selected keys exactly, the rest replaced: equals dense attention when every cluster is one key repeated."""
    n, budget = 40, 13
    labels, keys, values = clustered(n, 1, identical=True)
    indices, ptr = upstream_metadata(labels, NLIST)
    stats = ca.ClusterStats(keys, values, indices, ptr, NLIST)
    replacement = ca.Replacement(stats, HEADS, variance=mode == 'mpvar')
    gen = torch.Generator().manual_seed(2)
    q = torch.randn(HEADS, 1, DIM, generator=gen)
    rows = torch.stack([torch.randperm(n, generator=gen)[:budget] for _ in range(HEADS)])
    kv = torch.arange(HEADS) // GROUPS
    sel_k = keys[kv].gather(1, rows[..., None].expand(-1, -1, DIM))
    sel_v = values[kv].gather(1, rows[..., None].expand(-1, -1, DIM))
    scale = 1 / math.sqrt(DIM)
    log_mass, rest_values = replacement.terms(q, rows, sel_k, sel_v, scale)
    logits = torch.cat([q @ sel_k.transpose(1, 2) * scale, log_mass], -1)
    weights = logits.softmax(-1)
    out = weights[..., :budget] @ sel_v + weights[..., budget:] @ rest_values
    dense = ((q @ keys[kv].transpose(1, 2)) * scale).softmax(-1) @ values[kv]
    assert torch.allclose(out, dense, atol=1e-5)


def test_replacement_terms_match_definition() -> None:
    """For general keys: log mass = log |rest| + q . mean(rest keys) / sqrt(d); value = mean of the rest values."""
    n, budget = 40, 11
    labels, keys, values = clustered(n, 3, identical=False)
    indices, ptr = upstream_metadata(labels, NLIST)
    replacement = ca.Replacement(ca.ClusterStats(keys, values, indices, ptr, NLIST), HEADS, variance=False)
    gen = torch.Generator().manual_seed(4)
    q = torch.randn(HEADS, 1, DIM, generator=gen)
    rows = torch.stack([torch.randperm(n, generator=gen)[:budget] for _ in range(HEADS)])
    kv = torch.arange(HEADS) // GROUPS
    sel_k = keys[kv].gather(1, rows[..., None].expand(-1, -1, DIM))
    sel_v = values[kv].gather(1, rows[..., None].expand(-1, -1, DIM))
    log_mass, rest_values = replacement.terms(q, rows, sel_k, sel_v, 0.25)
    for h in range(HEADS):
        rest = torch.ones(n, dtype=torch.bool)
        rest[rows[h]] = False
        for c in range(NLIST):
            members = rest & (labels[kv[h]] == c)
            if members.any():
                mean = keys[kv[h], members].mean(0)
                expected = math.log(members.sum()) + 0.25 * float(q[h, 0] @ mean)
                assert math.isclose(float(log_mass[h, 0, c]), expected, abs_tol=1e-4)
                assert torch.allclose(rest_values[h, c], values[kv[h], members].mean(0), atol=1e-5)
            else:
                assert math.isinf(float(log_mass[h, 0, c]))


@pytest.mark.parametrize('weight', [0.0, 1.0])
def test_merged_attention_is_exact_for_identical_keys(weight: float) -> None:
    """[sink | merged | window | generated] equals dense attention when every cluster outside the window is one key
    (and one value) repeated: the slot then carries the cluster's exact mass and value, and its variance is 0."""
    sink, n, window, generated = 3, 40, 5, 2
    labels, keys, values = clustered(n, 5, identical=True)
    gen = torch.Generator().manual_seed(6)
    keys[:, n - window:] = torch.randn(KV_HEADS, window, DIM, generator=gen)  # the window stays exact anyway
    values[:, n - window:] = torch.randn(KV_HEADS, window, DIM, generator=gen)
    indices, ptr = upstream_metadata(labels, NLIST)
    stats = ca.ClusterStats(keys, values, indices, ptr, NLIST)
    slots = ca.MergedSlots(keys, values, stats, window)
    assert torch.all(slots.variance[slots.counts > 0] < 1e-5)  # 0 up to rounding of E[k^2] - mean^2
    key_states = torch.cat([torch.randn(1, KV_HEADS, sink, DIM, generator=gen), keys[None],
                            torch.randn(1, KV_HEADS, generated, DIM, generator=gen)], dim=2)  # fmt: skip
    value_states = torch.cat([torch.randn(1, KV_HEADS, sink, DIM, generator=gen), values[None],
                              torch.randn(1, KV_HEADS, generated, DIM, generator=gen)], dim=2)  # fmt: skip
    q = torch.randn(1, HEADS, 1, DIM, generator=gen)
    out = ca.merged_attn_out(q, key_states, value_states, slots, sink + n, sink, window, weight)
    k, v = ca.repeat_kv(key_states, GROUPS), ca.repeat_kv(value_states, GROUPS)
    dense = ((q @ k.transpose(2, 3)) / math.sqrt(DIM)).softmax(-1) @ v
    assert torch.allclose(out, dense.transpose(1, 2).reshape(1, 1, -1), atol=1e-5)


def test_merged_slots_exclude_the_window_and_count_bytes() -> None:
    n, window = 40, 7
    labels, keys, values = clustered(n, 7, identical=False)
    indices, ptr = upstream_metadata(labels, NLIST)
    slots = ca.MergedSlots(keys, values, ca.ClusterStats(keys, values, indices, ptr, NLIST), window)
    inner = labels[:, : n - window]
    for c in range(NLIST):
        assert torch.equal(slots.counts[:, c], (inner == c).sum(1).float())
    assert slots.kv_bytes(0.0) == 2 * KV_HEADS * NLIST * DIM * 4 + KV_HEADS * NLIST * 4
    assert slots.kv_bytes(1.0) == slots.kv_bytes(0.0) + KV_HEADS * NLIST * DIM * 4
