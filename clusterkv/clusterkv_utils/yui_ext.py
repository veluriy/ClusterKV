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
import os
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.attention import SDPBackend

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


def llama3_rope_(rope_scaling: dict, rope_theta: float, q: Tensor, k: Tensor, start: int, cache: dict,
                 same_position: bool = False) -> None:
    """Llama-3.1 RoPE (rope_type llama3) in place on NHD q [L, H, D] and k [L, Hkv, D] at positions start .. start+L-1,
    with FlashInfer's fused kernel (one launch for q and k; the positions of a one-token step are reused across layers).
    ``hf_rope_`` is the same rotation through HF's module (the reference of the tests)."""
    import flashinfer

    length = q.shape[0]
    key = (start, length, same_position)  # same_position: one token of each of ``length`` sequences at ``start``
    if cache.get('pos_key') == key:
        pos = cache['pos']
    else:
        pos = torch.arange(start, start + length, dtype=torch.int32, device=q.device)
        if same_position:
            pos = torch.full((length,), start, dtype=torch.int32, device=q.device)
        cache.update(pos_key=key, pos=pos)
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


GET_NEIGH_C_MAX = 256  # upstream's get_neigh_c sorts in one 256-thread block: clusters beyond 256 are never scored


def variance_neighbors(q: Tensor, controller, layer_idx: int, variance: bool = True) -> None:
    """Fill controller.neigh_c / neigh_c_size with every query head's clusters in descending score (exact sort).

    q [1, H, D]; the score is q . mu_c / sqrt(d) (+ (1 / 2d) sum_j q_j^2 sigma_cj^2 with ``variance``), mu_c being
    ClusterKV's centroid. Without the variance it replaces upstream's kernel when the layer has more than
    GET_NEIGH_C_MAX clusters (the kernel's order is then wrong; with fewer it is upstream's own, approximate, sort).
    """
    groups = controller.num_key_value_groups
    centroids = controller.centroids[layer_idx]  # [Hkv, m, D]
    heads_kv, nlist, dim = centroids.shape
    qg = q.reshape(heads_kv, groups, dim)
    if variance:
        score = variants.variance_score(qg, centroids, controller.stats[layer_idx].var_k, 1 / math.sqrt(dim))
    else:
        score = torch.matmul(qg.float(), centroids.float().transpose(-1, -2))
    order = score.reshape(heads_kv * groups, nlist).argsort(dim=-1, descending=True)
    sizes = controller.cluster_size[layer_idx].repeat_interleave(groups, 0)
    controller.neigh_c.copy_(order)
    controller.neigh_c_size.copy_(sizes.gather(1, order))


def _replacement_core(q: Tensor, o: Tensor, lse: Tensor, sel: Tensor, neigh_c: Tensor, neigh_c_size: Tensor,
                      kv: Tensor, counts: Tensor, mean_k_all: Tensor, var_k_all: Tensor, mean_v_all: Tensor,
                      with_variance: bool) -> Tensor:
    """Exact output o [1, H, D] with its log-sum-exp lse [H] (FlashInfer's base-2 units) plus one replacement term
    per cluster for the keys the selection dropped: log mass log |c_rest| + q . mu_rest / sqrt(d) (+ v / 2), value the
    mean value of the dropped keys. The boundary cluster, cut by the budget, keeps its selected members exact and is
    reduced to the dropped ones (its kept members are the tail of the selection, as get_sel_indices writes them).

    The whole-cluster terms are batched over the query heads of a KV head (no per-head copy of the statistics); only
    the boundary cluster of every head gets its own term.
    """
    _, heads, dim = q.shape
    heads_kv, nlist = counts.shape
    groups = heads // heads_kv
    scale = 1 / math.sqrt(dim)
    kv_head = torch.arange(heads, device=q.device) // groups
    budget = sel.shape[1]  # sel [H, T]: the selected positions, already offset by the sink
    order = neigh_c.long()
    sizes = neigh_c_size.float()
    prefix = sizes.cumsum(-1) - sizes
    kept = (budget - prefix).clamp_min(0).minimum(sizes)
    partial = (kept > 0) & (kept < sizes)  # the boundary cluster (at most one per head)
    rest = torch.zeros_like(sizes).scatter(1, order, torch.where(partial, 0.0, sizes - kept))  # [H, m] by cluster id
    qf = q[0].float()  # [H, D]
    qg = qf.view(heads_kv, groups, dim)
    log_mass = torch.bmm(qg, mean_k_all.transpose(1, 2)) * scale  # [Hkv, G, m]
    if with_variance:
        log_mass += 0.5 * variants.variance_term(qg, var_k_all, scale)
    log_mass = log_mass.view(heads, nlist) + torch.where(rest > 0, rest.clamp_min(1).log(), float('-inf'))

    has_boundary = partial.any(-1)  # [H]
    boundary_prefix = torch.where(has_boundary, (prefix * partial).sum(-1), float(budget))
    boundary = (order * partial).sum(-1)  # cluster id of the boundary (0 if none: its term gets weight 0)
    tail = (torch.arange(budget, device=q.device)[None] >= boundary_prefix[:, None]).float()[:, None]  # [H, 1, T]
    rows = kv[sel.long(), :, 0, kv_head[:, None], :].float()  # [H, T, 2, D]
    kept_k = torch.bmm(tail, rows[:, :, 0])[:, 0]  # [H, D]
    kept_v = torch.bmm(tail, rows[:, :, 1])[:, 0]
    n_b = counts[kv_head, boundary]  # [H]
    left = (n_b - (kept * partial).sum(-1)).clamp_min(1)  # dropped members of the boundary
    old_k = mean_k_all[kv_head, boundary]  # [H, D]
    mean_b = (old_k * n_b[:, None] - kept_k) / left[:, None]
    log_b = (qf * mean_b).sum(-1) * scale + torch.where(has_boundary, left.log(), float('-inf'))
    if with_variance:
        kept_k2 = torch.bmm(tail, rows[:, :, 0].square())[:, 0]
        second = (var_k_all[kv_head, boundary] + old_k.square()) * n_b[:, None] - kept_k2
        var_b = torch.where(left[:, None] > 1, (second / left[:, None] - mean_b.square()).clamp_min(0), 0.0)
        log_b = log_b + 0.5 * (qf.square() * var_b).sum(-1) * scale**2
    value_b = (mean_v_all[kv_head, boundary] * n_b[:, None] - kept_v) / left[:, None]

    weights = torch.cat([lse.float()[:, None] * LOG2, log_b[:, None], log_mass], -1).softmax(-1)  # [H, 2 + m]
    out = weights[:, :1] * o[0].float() + weights[:, 1:2] * value_b
    out = out + torch.bmm(weights[:, 2:].reshape(heads_kv, groups, nlist), mean_v_all).view(heads, dim)
    return out.to(o.dtype)[None]


_COMPILED: dict[bool, object] = {}


def replacement_output(q: Tensor, o: Tensor, lse: Tensor, controller, layer_idx: int, with_variance: bool) -> Tensor:
    """``_replacement_core`` on the controller's selection and statistics of the layer, compiled with torch.compile
    (one graph per ``with_variance``; about 25 small operations per layer otherwise, which the per-step CPU launch
    cost dominates). YUI_KV_COMPILE=0 runs it eagerly."""
    stats: ClusterStats = controller.stats[layer_idx]
    args = (q, o, lse, controller.sel_token_indices, controller.neigh_c, controller.neigh_c_size,
            controller.kv_cache[layer_idx], stats.counts, stats.mean_k, stats.var_k, stats.mean_v, with_variance)
    if os.environ.get('YUI_KV_COMPILE', '1') == '0':
        return _replacement_core(*args)
    if with_variance not in _COMPILED:
        _COMPILED[with_variance] = torch.compile(_replacement_core, dynamic=False)
    return _COMPILED[with_variance](*args)


class MergedCache:
    """Compact KV of the merge option for the layers >= 2: [sink | one slot per cluster | window | generated], for
    ``batch`` sequences (the controllers of a batch share one cache, each its slot), so that a batched decode step
    attends for all sequences at once.

    Keys and values are [batch, Hkv, capacity, D] in the model dtype; a merged slot holds the mean key / value of its
    cluster and its logit gets log |c| + R(lambda v_c(q), log |c|) (empty clusters -inf); the other slots get no bias.
    """

    def __init__(self, num_layers: int, heads_kv: int, dim: int, sink: int, nlist: int, window: int,
                 max_new_tokens: int, weight: float, dtype: torch.dtype, device: torch.device,
                 batch: int = 1) -> None:  # fmt: skip
        self.sink, self.nlist, self.window, self.weight = sink, nlist, window, weight
        self.capacity = sink + nlist + window + max_new_tokens
        self.prefix_len = sink + nlist + window
        self.k: list[Tensor | None] = [None] * num_layers
        self.v: list[Tensor | None] = [None] * num_layers
        self.bias: list[Tensor | None] = [None] * num_layers  # [batch, Hkv, 1, capacity]: log |c| on merged slots
        self.counts: list[Tensor | None] = [None] * num_layers  # [batch, Hkv, m] float32
        self.var: list[Tensor | None] = [None] * num_layers  # [batch, Hkv, m, D] in the model dtype (lambda > 0)
        for i in range(2, num_layers):
            self.k[i] = torch.zeros(batch, heads_kv, self.capacity, dim, dtype=dtype, device=device)
            self.v[i] = torch.zeros(batch, heads_kv, self.capacity, dim, dtype=dtype, device=device)
            self.bias[i] = torch.zeros(batch, heads_kv, 1, self.capacity, dtype=dtype, device=device)
            self.counts[i] = torch.zeros(batch, heads_kv, nlist, dtype=torch.float32, device=device)
            if weight != 0:
                self.var[i] = torch.zeros(batch, heads_kv, nlist, dim, dtype=dtype, device=device)

    def compact(self, layer_idx: int, k: Tensor, v: Tensor, stats: ClusterStats, slot: int = 0) -> None:
        """Fill one sequence's slot from the prefill k, v (NHD, all prompt tokens) and the middle clusters' stats."""
        sink, nlist, window = self.sink, self.nlist, self.window
        length = k.shape[0]
        ck, cv = self.k[layer_idx][slot], self.v[layer_idx][slot]
        ck[:, :sink] = k[:sink].transpose(0, 1)
        cv[:, :sink] = v[:sink].transpose(0, 1)
        ck[:, sink : sink + nlist] = stats.mean_k.to(ck.dtype)
        cv[:, sink : sink + nlist] = stats.mean_v.to(cv.dtype)
        ck[:, sink + nlist : self.prefix_len] = k[length - window :].transpose(0, 1)
        cv[:, sink + nlist : self.prefix_len] = v[length - window :].transpose(0, 1)
        self.counts[layer_idx][slot] = stats.counts
        log_size = torch.where(stats.counts > 0, stats.counts.clamp_min(1).log(), float('-inf'))
        self.bias[layer_idx][slot].zero_()
        self.bias[layer_idx][slot, :, 0, sink : sink + nlist] = log_size.to(ck.dtype)
        if self.weight != 0:
            limit = torch.finfo(ck.dtype).max
            self.var[layer_idx][slot] = stats.var_k.clamp_max(limit).to(ck.dtype)

    def copy_slot(self, src: int, dst: int) -> None:
        for tensors in (self.k, self.v, self.bias, self.counts, self.var):
            for t in tensors:
                if t is not None:
                    t[dst] = t[src]

    def append(self, layer_idx: int, position: int, k: Tensor, v: Tensor, slots: slice) -> None:
        """Write one generated token per sequence (k, v [S, Hkv, D]) at slot ``position``."""
        self.k[layer_idx][slots, :, position] = k
        self.v[layer_idx][slots, :, position] = v

    def attend(self, layer_idx: int, q: Tensor, length: int, slots: slice) -> Tensor:
        """Decode attention of q [S, H, D] (S sequences) over their first ``length`` slots -> [S, H, D]."""
        ck, cv = self.k[layer_idx][slots, :, :length], self.v[layer_idx][slots, :, :length]
        seqs, heads_kv, _, dim = ck.shape
        heads = q.shape[1]
        groups = heads // heads_kv
        qg = q.reshape(seqs, heads_kv, groups, dim)
        bias = self.bias[layer_idx][slots, :, :, :length]  # [S, Hkv, 1, n]
        if self.weight != 0:
            merged = slice(self.sink, self.sink + self.nlist)
            counts = self.counts[layer_idx][slots].reshape(seqs * heads_kv, self.nlist)
            var = self.var[layer_idx][slots].reshape(seqs * heads_kv, self.nlist, dim).float()
            v = self.weight * variants.variance_term(qg.reshape(seqs * heads_kv, groups, dim), var, 1 / math.sqrt(dim))
            rem = variants.rem_cgf(v, counts.clamp_min(1).log()[:, None, :])  # [S * Hkv, G, m]
            bias = bias.expand(-1, -1, groups, -1).clone()
            bias[..., merged] += rem.reshape(seqs, heads_kv, groups, self.nlist).to(bias.dtype)
        # cuDNN's SDPA has no plan for this shape (and needs NVRTC): memory-efficient kernel, or the math fallback
        with torch.nn.attention.sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            out = torch.nn.functional.scaled_dot_product_attention(qg, ck, cv, attn_mask=bias)  # [S, Hkv, G, D]
        return out.reshape(seqs, heads, dim)

    def storage(self) -> dict[str, int]:
        """Bytes held on the GPU: compact KV, and the slot biases / cluster sizes / variances of the merged slots."""
        kv = sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)
        meta = sum(t.numel() * t.element_size() for t in self.bias + self.counts + self.var if t is not None)
        return {'merged_kv_bytes': kv, 'merged_meta_bytes': meta}
