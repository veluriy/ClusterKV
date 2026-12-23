"""Efficiency-path pieces of the options added for YUI-KV (see YUI_KV_CHANGES.md).

- ``hf_rope_``: RoPE through HF's ``LlamaRotaryEmbedding`` (any rope_type it knows, e.g. Llama-3.1's llama3), in place
  on the NHD q / k of ClusterKV's attention; the upstream kernel only knows the plain and linear RoPE.
- ``cluster_stats``: per-cluster count, mean key, per-dimension key variance and mean value of a built index.
- ``variance_neighbors``: the cluster order of the variance score (replaces the kernel ``get_neigh_c``).
- ``replacement_output``: Multipole-style replacement of the clusters the selection dropped, merged with the exact
  attention through its log-sum-exp.
- ``MergedCache``: the merge compaction (one slot per cluster) and its decode attention.

Statistics are float32; shapes are noted as [heads, clusters, head_dim] etc. (NHD = [tokens, heads, head_dim]).
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from clusterkv import variants

STATS_CHUNK = 16384  # tokens per scatter in cluster_stats (bounds the float32 temporaries at long contexts)
LOG2 = math.log(2.0)


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def hf_rope_(rotary_emb: torch.nn.Module, q: Tensor, k: Tensor, start: int, cache: dict, chunk: int = 16384) -> None:
    """Rotate NHD q [L, H, D] and k [L, Hkv, D] in place for positions start .. start + L - 1.

    cos / sin come from ``rotary_emb(x, position_ids)`` exactly as HF computes them; a one-token step reuses them
    across layers through ``cache`` (keyed by the position).
    """
    length = q.shape[0]
    if rotary_emb.inv_freq.device != q.device:  # a non-persistent buffer: created where the model was built
        rotary_emb.to(q.device)
    for s in range(0, length, chunk):
        e = min(length, s + chunk)
        key = (start + s, e - s)
        if cache.get('key') == key:
            cos, sin = cache['cos'], cache['sin']
        else:
            position_ids = torch.arange(start + s, start + e, device=q.device)[None]
            cos, sin = rotary_emb(q, position_ids)  # [1, n, D] in q's dtype
            cos, sin = cos[0, :, None, :], sin[0, :, None, :]
            if e - s == 1:
                cache.update(key=key, cos=cos, sin=sin)
        for x in (q[s:e], k[s:e]):
            x.copy_(x * cos + _rotate_half(x) * sin)


def llama3_rope_(rope_scaling: dict, rope_theta: float, q: Tensor, k: Tensor, start: int, cache: dict) -> None:
    """Llama-3.1 RoPE (rope_type llama3) in place on NHD q [L, H, D] and k [L, Hkv, D] at positions start .. start+L-1,
    with FlashInfer's fused kernel (one launch for q and k; the positions of a one-token step are reused across layers).
    ``hf_rope_`` is the same rotation through HF's module (the reference of the tests)."""
    import flashinfer

    length = q.shape[0]
    if cache.get('pos_key') == (start, length):
        pos = cache['pos']
    else:
        pos = torch.arange(start, start + length, dtype=torch.int32, device=q.device)
        cache.update(pos_key=(start, length), pos=pos)
    flashinfer.apply_llama31_rope_pos_ids_inplace(
        q, k, pos, interleave=False, rope_scale=float(rope_scaling['factor']), rope_theta=float(rope_theta),
        low_freq_factor=float(rope_scaling['low_freq_factor']),
        high_freq_factor=float(rope_scaling['high_freq_factor']),
        old_context_len=int(rope_scaling['original_max_position_embeddings']),
    )


@dataclass
class ClusterStats:
    """Per-cluster statistics of one layer: counts [Hkv, m], mean / variance of keys and mean of values [Hkv, m, D]."""

    counts: Tensor
    mean_k: Tensor
    var_k: Tensor
    mean_v: Tensor | None

    def cat(self, other: 'ClusterStats') -> 'ClusterStats':
        """Append the clusters of a later build (decode-time clustering of generated tokens)."""
        mean_v = None if self.mean_v is None or other.mean_v is None else torch.cat([self.mean_v, other.mean_v], 1)
        return ClusterStats(
            torch.cat([self.counts, other.counts], 1),
            torch.cat([self.mean_k, other.mean_k], 1),
            torch.cat([self.var_k, other.var_k], 1),
            mean_v,
        )


def cluster_stats(keys: Tensor, labels: Tensor, nlist: int, values: Tensor | None = None) -> ClusterStats:
    """Statistics of the keys [Hkv, n, D] (and NHD values [n, Hkv, D]) grouped by labels [Hkv, n]."""
    heads, n, dim = keys.shape
    counts = torch.zeros(heads, nlist, dtype=torch.float32, device=keys.device)
    sums = torch.zeros(heads, nlist, dim, dtype=torch.float32, device=keys.device)
    squares = torch.zeros_like(sums)
    value_sums = torch.zeros_like(sums) if values is not None else None
    for s in range(0, n, STATS_CHUNK):
        e = min(n, s + STATS_CHUNK)
        c, x, x2 = variants.member_sums(keys[:, s:e], labels[:, s:e], nlist)
        counts += c
        sums += x
        squares += x2
        if values is not None and value_sums is not None:
            index = labels[:, s:e].long()[..., None].expand(-1, -1, dim)
            value_sums.scatter_add_(1, index, values[s:e].transpose(0, 1).float())
    mean_k, var_k = variants.moments(counts, sums, squares)
    mean_v = None if value_sums is None else value_sums / counts.clamp_min(1)[..., None]
    return ClusterStats(counts, mean_k, var_k, mean_v)


def variance_neighbors(q: Tensor, controller, layer_idx: int) -> None:
    """Fill controller.neigh_c / neigh_c_size with every query head's clusters in descending variance score.

    q [1, H, D]; the score is q . mu_c / sqrt(d) + (1 / 2d) sum_j q_j^2 sigma_cj^2 with ClusterKV's centroid as mu_c.
    """
    groups = controller.num_key_value_groups
    centroids = controller.centroids[layer_idx]  # [Hkv, m, D]
    heads_kv, nlist, dim = centroids.shape
    qg = q.reshape(heads_kv, groups, dim)
    score = variants.variance_score(qg, centroids, controller.stats[layer_idx].var_k, 1 / math.sqrt(dim))
    order = score.reshape(heads_kv * groups, nlist).argsort(dim=-1, descending=True)
    sizes = controller.cluster_size[layer_idx].repeat_interleave(groups, 0)
    controller.neigh_c.copy_(order)
    controller.neigh_c_size.copy_(sizes.gather(1, order))


def replacement_output(q: Tensor, o: Tensor, lse: Tensor, controller, layer_idx: int, with_variance: bool) -> Tensor:
    """Exact output o [1, H, D] with its log-sum-exp lse [H] (FlashInfer's base-2 units) plus one replacement term
    per cluster for the keys the selection dropped: log mass log |c_rest| + q . mu_rest / sqrt(d) (+ v / 2), value the
    mean value of the dropped keys. The boundary cluster, cut by the budget, keeps its selected members exact and is
    reduced to the dropped ones (its kept members are the tail of the selection, as get_sel_indices writes them)."""
    stats: ClusterStats = controller.stats[layer_idx]
    heads, dim = q.shape[1], q.shape[2]
    groups = controller.num_key_value_groups
    kv_head = torch.arange(heads, device=q.device) // groups
    sel = controller.sel_token_indices  # [H, T], already offset by the sink
    budget = sel.shape[1]
    order = controller.neigh_c.long()
    sizes = controller.neigh_c_size.float()
    prefix = sizes.cumsum(-1) - sizes
    kept = (budget - prefix).clamp_min(0).minimum(sizes)
    rest_sorted = sizes - kept
    rest = torch.zeros_like(sizes).scatter_(1, order, rest_sorted)  # [H, m] by cluster id

    partial = (kept > 0) & (kept < sizes)
    has_boundary = partial.any(-1)  # [H]
    boundary_prefix = torch.where(has_boundary, (prefix * partial).sum(-1), torch.full_like(prefix[:, 0], budget))
    boundary = (order * partial).sum(-1)  # cluster id of the boundary (0 if none, masked below)
    tail = torch.arange(budget, device=q.device)[None] >= boundary_prefix[:, None]  # kept members of the boundary
    rows = controller.kv_cache[layer_idx][sel.long(), :, 0, kv_head[:, None], :]  # [H, T, 2, D]
    weight = tail[..., None].float()
    kept_k = (rows[:, :, 0].float() * weight).sum(1)
    kept_k2 = (rows[:, :, 0].float().square() * weight).sum(1)
    kept_v = (rows[:, :, 1].float() * weight).sum(1)

    mean_k = stats.mean_k.index_select(0, kv_head)  # [H, m, D]
    var_k = stats.var_k.index_select(0, kv_head)
    mean_v = stats.mean_v.index_select(0, kv_head)
    counts = stats.counts.index_select(0, kv_head)
    index = boundary[:, None, None].expand(-1, 1, dim)
    n_b = counts.gather(1, boundary[:, None])[..., None]  # [H, 1, 1]
    left = rest.gather(1, boundary[:, None])[..., None]
    old_k = mean_k.gather(1, index)
    new_k = (old_k * n_b - kept_k[:, None]) / left.clamp_min(1)
    second = (var_k.gather(1, index) + old_k.square()) * n_b - kept_k2[:, None]
    new_var = torch.where(left > 1, (second / left.clamp_min(1) - new_k.square()).clamp_min(0), 0)
    new_v = (mean_v.gather(1, index) * n_b - kept_v[:, None]) / left.clamp_min(1)
    use = has_boundary[:, None, None]
    mean_k = mean_k.scatter(1, index, torch.where(use, new_k, old_k))
    var_k = var_k.scatter(1, index, torch.where(use, new_var, var_k.gather(1, index)))
    mean_v = mean_v.scatter(1, index, torch.where(use, new_v, mean_v.gather(1, index)))

    log_mass = variants.replacement_log_mass(
        q[0][:, None], rest, mean_k, var_k if with_variance else None, 1 / math.sqrt(dim)
    )[:, 0]  # [H, m]
    weights = torch.cat([lse.float()[:, None] * LOG2, log_mass], -1).softmax(-1)
    out = weights[:, :1] * o[0].float() + torch.bmm(weights[:, None, 1:], mean_v)[:, 0]
    return out.to(o.dtype)[None]


class MergedCache:
    """Compact KV of the merge option for the layers >= 2: [sink | one slot per cluster | window | generated].

    Keys and values are HND [Hkv, capacity, D] in the model dtype; a merged slot holds the mean key / value of its
    cluster and its logit gets log |c| + R(lambda v_c(q), log |c|) (empty clusters -inf); the other slots get no bias.
    """

    def __init__(self, num_layers: int, heads_kv: int, dim: int, sink: int, nlist: int, window: int,
                 max_new_tokens: int, weight: float, dtype: torch.dtype, device: torch.device) -> None:  # fmt: skip
        self.sink, self.nlist, self.window, self.weight = sink, nlist, window, weight
        self.capacity = sink + nlist + window + max_new_tokens
        self.k = [None] * num_layers
        self.v = [None] * num_layers
        for i in range(2, num_layers):
            self.k[i] = torch.zeros(heads_kv, self.capacity, dim, dtype=dtype, device=device)
            self.v[i] = torch.zeros(heads_kv, self.capacity, dim, dtype=dtype, device=device)
        self.counts: list[Tensor | None] = [None] * num_layers  # [Hkv, m] float32
        self.var: list[Tensor | None] = [None] * num_layers  # [Hkv, m, D] in the model dtype (lambda > 0)
        self.prefix_len = sink + nlist + window

    def compact(self, layer_idx: int, k: Tensor, v: Tensor, stats: ClusterStats) -> None:
        """Fill the layer from the prefill k, v (NHD, all prompt tokens) and the statistics of the middle clusters."""
        sink, nlist, window = self.sink, self.nlist, self.window
        length = k.shape[0]
        ck, cv = self.k[layer_idx], self.v[layer_idx]
        ck[:, :sink] = k[:sink].transpose(0, 1)
        cv[:, :sink] = v[:sink].transpose(0, 1)
        ck[:, sink : sink + nlist] = stats.mean_k.to(ck.dtype)
        cv[:, sink : sink + nlist] = stats.mean_v.to(cv.dtype)
        ck[:, sink + nlist : self.prefix_len] = k[length - window :].transpose(0, 1)
        cv[:, sink + nlist : self.prefix_len] = v[length - window :].transpose(0, 1)
        self.counts[layer_idx] = stats.counts
        if self.weight != 0:
            limit = torch.finfo(ck.dtype).max
            self.var[layer_idx] = stats.var_k.clamp_max(limit).to(ck.dtype)

    def append(self, layer_idx: int, position: int, k: Tensor, v: Tensor) -> None:
        """Write one generated token (k, v [1, Hkv, D]) at slot ``position``."""
        self.k[layer_idx][:, position] = k[0]
        self.v[layer_idx][:, position] = v[0]

    def attend(self, layer_idx: int, q: Tensor, length: int) -> Tensor:
        """Decode attention of q [1, H, D] over the first ``length`` slots -> [1, H, D]."""
        ck, cv = self.k[layer_idx][:, :length], self.v[layer_idx][:, :length]
        heads_kv, _, dim = ck.shape
        heads = q.shape[1]
        qg = q.reshape(heads_kv, heads // heads_kv, dim).float()
        scale = 1 / math.sqrt(dim)
        logits = torch.bmm(qg, ck.float().transpose(1, 2)) * scale  # [Hkv, G, n]
        var = self.var[layer_idx].float() if self.var[layer_idx] is not None else None
        bias = variants.merged_slot_bias(qg, self.counts[layer_idx], var, self.weight, scale)
        merged = slice(self.sink, self.sink + self.nlist)
        logits[:, :, merged] += bias
        out = torch.bmm(logits.softmax(-1), cv.float())  # [Hkv, G, D]
        return out.reshape(1, heads, dim).to(q.dtype)

    def storage(self) -> dict[str, int]:
        """Bytes held on the GPU: compact KV, and the cluster sizes / variances of the merged slots."""
        kv = sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)
        meta = sum(t.numel() * t.element_size() for t in self.counts + self.var if t is not None)
        return {'merged_kv_bytes': kv, 'merged_meta_bytes': meta}
