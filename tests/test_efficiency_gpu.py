"""GPU tests of the efficiency path (clusterkv/): RoPE, the LSE of the decode kernel, the YUI-KV options, batching.

The tests with a real model need LLAMA31_PATH (a Llama-3.1-8B-Instruct checkpoint directory); all need CUDA.
"""

import math
import os

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs CUDA', allow_module_level=True)

from transformers import LlamaConfig  # noqa: E402
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding  # noqa: E402

import clusterkv.utils  # noqa: E402
from clusterkv import variants  # noqa: E402
from clusterkv.clusterkv_utils import (  # noqa: E402
    BatchDecodeWithPagedKVCacheWrapper,
    ClusterKVController,
    append_kv,
    build_cluster,
    decode_sparse_attn,
    update_sel_indices,
    yui_ext,
)

DEV = torch.device('cuda:0')
H, HKV, D = 32, 8, 128
LLAMA31 = os.environ.get('LLAMA31_PATH')


def test_kernel_rope_matches_hf_without_scaling() -> None:
    """Upstream's RoPE kernel and HF's RoPE agree (Llama-3 settings: theta 5e5, no scaling)."""
    torch.manual_seed(0)
    config = LlamaConfig(hidden_size=H * D, num_attention_heads=H, num_key_value_heads=HKV, rope_theta=500000.0)
    q = torch.randn(37, H, D, dtype=torch.float16, device=DEV)
    k = torch.randn(37, HKV, D, dtype=torch.float16, device=DEV)
    q1, k1, q2, k2 = q.clone(), k.clone(), q.clone(), k.clone()
    clusterkv.utils.apply_rope_in_place(q1, k1, 1000, rope_scale=None, rope_theta=500000.0)
    yui_ext.hf_rope_(LlamaRotaryEmbedding(config=config).to(DEV), q2, k2, 1000, {})
    assert (q1.float() - q2.float()).abs().max() < 2e-2
    assert (k1.float() - k2.float()).abs().max() < 2e-2


def test_hf_rope_llama3_matches_hf_apply() -> None:
    """hf_rope_ (chunked, cached) equals HF's apply_rotary_pos_emb with the llama3 rope_type."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    config = LlamaConfig(hidden_size=H * D, num_attention_heads=H, num_key_value_heads=HKV, rope_theta=500000.0,
                         rope_scaling={'rope_type': 'llama3', 'factor': 8.0, 'low_freq_factor': 1.0,
                                       'high_freq_factor': 4.0, 'original_max_position_embeddings': 8192})  # fmt: skip
    rope = LlamaRotaryEmbedding(config=config).to(DEV)
    q = torch.randn(50, H, D, dtype=torch.float16, device=DEV)
    k = torch.randn(50, HKV, D, dtype=torch.float16, device=DEV)
    q1, k1 = q.clone(), k.clone()
    yui_ext.hf_rope_(rope, q1, k1, 20000, {}, chunk=16)
    cos, sin = rope(q, torch.arange(20000, 20050, device=DEV)[None])
    q2, k2 = apply_rotary_pos_emb(q.transpose(0, 1)[None], k.transpose(0, 1)[None], cos, sin)
    assert torch.equal(q1, q2[0].transpose(0, 1))
    assert torch.equal(k1, k2[0].transpose(0, 1))
    # the fused kernel used by ClusterKVAttention (FlashInfer) gives the same rotation up to rounding (its sin / cos
    # differ from HF's float32 ones in the last bits; about 0.3 % of |x| here)
    q3, k3 = q.clone(), k.clone()
    yui_ext.llama3_rope_(config.rope_scaling, config.rope_theta, q3, k3, 20000, {})
    assert (q3.float() - q1.float()).abs().max() < 2e-2
    assert (k3.float() - k1.float()).abs().max() < 2e-2


def test_decode_kernel_lse() -> None:
    """forward_with_lse leaves the output unchanged and lse * ln 2 is the natural log-sum-exp of the scaled logits.

    The kernel reads the pages [0, indptr[1]) and then the last page again (upstream passes indptr[1] = kv_seqlen, so
    the current token counts twice); indptr[1] = kv_seqlen - 1 reads every page once (exact_rows).
    """
    torch.manual_seed(1)
    n = 700
    kv = torch.randn(n, 2, 1, HKV, D, dtype=torch.float16, device=DEV)
    q = torch.randn(1, H, D, dtype=torch.float16, device=DEV)
    keys = kv[:, 0, 0].float().repeat_interleave(H // HKV, 1)  # [n, H, D]
    values = kv[:, 1, 0].float().repeat_interleave(H // HKV, 1)
    empty = torch.empty(1, device=DEV)
    for num_rows, rows in ((n, list(range(n)) + [n - 1]), (n - 1, list(range(n)))):
        indptr = torch.tensor([0, num_rows], dtype=torch.int32, device=DEV)
        handler = BatchDecodeWithPagedKVCacheWrapper('NHD')
        handler.begin_forward(indptr, H, HKV, D, 1, torch.float16)
        o1, o2 = torch.empty_like(q), torch.empty_like(q)
        lse = torch.empty(H, dtype=torch.float32, device=DEV)
        handler.forward(q, o1, kv, empty, indptr, 1, n - 1)
        handler.forward_with_lse(q, o2, lse, kv, empty, indptr, 1, n - 1)
        handler.end_forward()
        logits = torch.einsum('hd,nhd->hn', q[0].float(), keys[rows]) / math.sqrt(D)
        reference = torch.einsum('hn,nhd->hd', logits.softmax(-1), values[rows])
        assert torch.equal(o1, o2)
        assert (o1[0].float() - reference).abs().max() < 5e-3, num_rows
        assert (lse * math.log(2) - logits.logsumexp(-1)).abs().max() < 1e-2, num_rows


def test_sparse_decode_reads_rows_by_kv_head() -> None:
    """Upstream's sparse decode (GQA, GPU-resident): the query heads of KV head g read row g of the [num_heads, E]
    index (not their own rows), one entry past it (the next row's first), and the current token as the last page."""
    torch.manual_seed(5)
    n, entries = 700, 100
    kv = torch.randn(n, 2, 1, HKV, D, dtype=torch.float16, device=DEV)
    q = torch.randn(1, H, D, dtype=torch.float16, device=DEV)
    rows = torch.stack([torch.randperm(n - 1, device=DEV)[:entries] for _ in range(H)]).int()
    indptr = torch.tensor([0, entries + 1], dtype=torch.int32, device=DEV)  # as upstream: entries + the last page
    handler = BatchDecodeWithPagedKVCacheWrapper('NHD')
    handler.begin_forward(indptr, H, HKV, D, 1, torch.float16)
    o = torch.empty_like(q)
    handler.forward(q, o, kv, rows, indptr, 1, n - 1)
    handler.end_forward()
    for h in range(H):
        g = h // (H // HKV)
        index = rows[g].long().tolist() + [rows[g + 1, 0].item(), n - 1]
        logits = (q[0, h].float() @ kv[index, 0, 0, g].float().T) / math.sqrt(D)
        assert (o[0, h].float() - logits.softmax(-1) @ kv[index, 1, 0, g].float()).abs().max() < 5e-3


def tiny_controller(prompt: int, budget: int, nlist: int, **options: object) -> tuple[ClusterKVController, torch.Tensor]:
    """A 3-layer controller whose layer 2 holds a random prompt (built index); returns it and the prompt's NHD KV."""
    torch.manual_seed(2)
    controller = ClusterKVController(
        num_layers=3, num_heads=H, num_kv_heads=HKV, head_dim=D, nlist=nlist, niter=5, token_budget=budget,
        max_seq_len=prompt + 64, dtype=torch.float16, device=DEV, full=False, sink=4, window=320, window_nlist=8,
        offload=False, kmeans_seed=0, overlap_build=False, **options,
    )  # fmt: skip
    kv = torch.randn(prompt, 2, HKV, D, dtype=torch.float16, device=DEV)
    kv[:, 0] += torch.randn(nlist, 1, HKV, D, dtype=torch.float16, device=DEV).repeat(prompt // nlist + 1, 1, 1, 1)[
        :prompt, 0
    ] * 2  # some cluster structure
    controller.prepare_metadata(prompt)
    controller.begin_forward(prompt)
    append_kv(kv[:, 0].contiguous(), kv[:, 1].contiguous(), controller, 2)
    build_cluster(controller, 2, kv[controller.sink:, 0], 0, nlist, torch.cuda.default_stream(),
                  values=kv[controller.sink:, 1] if controller.replace else None, generator=controller.generator)
    controller.end_forward()
    return controller, kv


def decode_step(controller: ClusterKVController, q: torch.Tensor) -> torch.Tensor:
    """One decode step at layer 2 (a random new token) through the selection; returns the attention output."""
    k_new = torch.randn(1, HKV, D, dtype=torch.float16, device=DEV)
    controller.prepare_metadata(1)
    controller.begin_forward(1)
    append_kv(k_new, torch.randn_like(k_new), controller, 2)
    update_sel_indices(q, controller, 2)
    out = decode_sparse_attn(q, controller, 2, controller.sel_token_indices)
    return out


def test_variance_zero_orders_like_centroid_score() -> None:
    controller, _ = tiny_controller(600, 64, 16, score='variance')
    q = torch.randn(1, H, D, dtype=torch.float16, device=DEV)
    controller.stats[2].var_k.zero_()
    yui_ext.variance_neighbors(q, controller, 2)
    scores = torch.einsum('gd,gmd->gm', q[0].float(), controller.centroids[2].float().repeat_interleave(H // HKV, 0))
    expected = scores.argsort(-1, descending=True)
    assert torch.equal(controller.neigh_c.long(), expected)
    kernel_c, kernel_size = torch.empty_like(controller.neigh_c), torch.empty_like(controller.neigh_c_size)
    import clusterkv._clusterkv_knl as kernels

    kernels.get_neigh_c(q, controller.centroids[2], controller.cluster_size[2], kernel_c, kernel_size)
    # upstream's kernel sorts in shared memory (a bitonic network); its order is only reported
    same = (kernel_c.long() == expected).float()
    top = torch.tensor([len(set(kernel_c[h, :4].tolist()) & set(expected[h, :4].tolist())) / 4 for h in range(H)])
    print('kernel order: positions equal', same.mean().item(), 'heads fully equal', same.all(-1).float().mean().item(),
          'top-4 overlap', top.mean().item())


def test_more_than_256_clusters_are_sorted_exactly() -> None:
    """Upstream's get_neigh_c scores only 256 clusters; with more, the selection orders all of them by q . c."""
    controller, _ = tiny_controller(1200, 64, 400)
    q = torch.randn(1, H, D, dtype=torch.float16, device=DEV)
    update_sel_indices(q, controller, 2)
    scores = torch.einsum('gd,gmd->gm', q[0].float(), controller.centroids[2].float().repeat_interleave(H // HKV, 0))
    order = controller.neigh_c.long()
    assert torch.equal(order.sort(-1).values, torch.arange(400, device=DEV).expand(H, -1))  # every cluster once
    ordered = scores.gather(1, order)
    assert (ordered[:, 1:] <= ordered[:, :-1] + 1e-3).all()  # descending
    sizes = controller.cluster_size[2].repeat_interleave(H // HKV, 0)
    assert torch.equal(controller.neigh_c_size, sizes.gather(1, order))
    import clusterkv._clusterkv_knl as kernels

    kernel_c, kernel_size = torch.zeros_like(controller.neigh_c), torch.zeros_like(controller.neigh_c_size)
    kernels.get_neigh_c(q, controller.centroids[2], controller.cluster_size[2], kernel_c, kernel_size)
    print('upstream get_neigh_c with 400 clusters: distinct ids per head',
          [len(set(row.tolist())) for row in kernel_c[:4]], 'ids >= 256 present', bool((kernel_c >= 256).any()))


def test_replacement_matches_bruteforce() -> None:
    for mode in ('mp', 'mpvar'):
        controller, kv = tiny_controller(600, 64, 16, replace=mode)
        q = torch.randn(1, H, D, dtype=torch.float16, device=DEV)
        out = decode_step(controller, q)
        # the exact part as the kernel computes it, on the same rows
        rows = torch.cat([controller.sink_indices, controller.sel_token_indices, controller.cur_win_indices], -1)
        o = torch.empty_like(q)
        lse = torch.empty(H, dtype=torch.float32, device=DEV)
        controller._decode_handler.forward_with_lse(q, o, lse, controller.kv_cache[2], rows,
                                                    controller.kv_indptr_for_approx_decode, 1,
                                                    controller.kv_last_page_idx)  # fmt: skip
        controller.end_forward()
        sink = controller.sink
        members = controller.cluster_key_indices[2].long()  # [Hkv, n] by cluster
        ends = controller.cluster_size_ps[2].long()
        sizes = controller.cluster_size[2].long()
        reference = torch.empty(H, D, device=DEV)
        for h in range(H):
            g = h // (H // HKV)
            chosen = set((controller.sel_token_indices[h].long() - sink).tolist())
            logs, values = [lse[h].item() * math.log(2)], [o[0, h].float()]
            for c in range(sizes.shape[1]):
                ids = [i for i in members[g, ends[g, c] - sizes[g, c] : ends[g, c]].tolist() if i not in chosen]
                if not ids:
                    continue
                keys = kv[[sink + i for i in ids], 0, g].float()
                mean = keys.mean(0)
                log_mass = math.log(len(ids)) + (q[0, h].float() @ mean).item() / math.sqrt(D)
                if mode == 'mpvar':
                    var = keys.var(0, unbiased=False)
                    log_mass += 0.5 * (q[0, h].float().square() @ var).item() / D
                logs.append(log_mass)
                values.append(kv[[sink + i for i in ids], 1, g].float().mean(0))
            weights = torch.tensor(logs, device=DEV).softmax(0)
            reference[h] = (weights[:, None] * torch.stack(values)).sum(0)
        assert (out[0].float() - reference).abs().max() < 2e-2, mode


def test_merged_cache_with_singletons_is_full_attention() -> None:
    """Slots of one key each (log 1 = 0, variance 0) give the attention over all keys, at lambda 0 and 1."""
    torch.manual_seed(3)
    sink, nlist, window, n = 4, 40, 8, 52
    keys = torch.randn(HKV, n, D, dtype=torch.float16, device=DEV)
    values = torch.randn(HKV, n, D, dtype=torch.float16, device=DEV)
    q = torch.randn(1, H, D, dtype=torch.float16, device=DEV)
    for weight in (0.0, 1.0):
        cache = yui_ext.MergedCache(3, HKV, D, sink, nlist, window, 4, weight, torch.float16, DEV)
        stats = yui_ext.ClusterStats(torch.ones(HKV, nlist, device=DEV), keys[:, sink : sink + nlist].float(),
                                     torch.zeros(HKV, nlist, D, device=DEV), values[:, sink : sink + nlist].float())
        cache.compact(2, keys.transpose(0, 1), values.transpose(0, 1), stats)
        out = cache.attend(2, q, n, slice(0, 1))
        kf = keys.float().repeat_interleave(H // HKV, 0)
        vf = values.float().repeat_interleave(H // HKV, 0)
        reference = ((q[0].float()[:, None] @ kf.transpose(1, 2)) / math.sqrt(D)).softmax(-1) @ vf
        assert (out[0].float() - reference[:, 0]).abs().max() < 1e-2


def test_merge_compaction_matches_bruteforce() -> None:
    """Merged slots are the member means of the clusters of the middle keys, with log |c| (+ REM term) as bias."""
    torch.manual_seed(4)
    prompt, sink, nlist, window = 400, 4, 16, 8
    kv = torch.randn(prompt, 2, HKV, D, dtype=torch.float16, device=DEV)
    for weight in (0.0, 1.0):
        controller = ClusterKVController(
            num_layers=3, num_heads=H, num_kv_heads=HKV, head_dim=D, nlist=nlist, niter=5, token_budget=64,
            max_seq_len=prompt + 16, dtype=torch.float16, device=DEV, full=False, sink=sink, window=320,
            window_nlist=8, offload=False, merge_weight=weight, merge_window=window, max_new_tokens=8, kmeans_seed=0,
        )  # fmt: skip
        build_cluster(controller, 2, kv[sink : prompt - window, 0], 0, nlist, torch.cuda.default_stream(),
                      values=kv[sink : prompt - window, 1], generator=controller.generator)
        stats = controller.stats[2]
        controller.merged.compact(2, kv[:, 0], kv[:, 1], stats)
        members, ends, sizes = (controller.cluster_key_indices[2].long(), controller.cluster_size_ps[2].long(),
                                controller.cluster_size[2].long())  # fmt: skip
        for g in range(HKV):
            for c in range(nlist):
                ids = members[g, ends[g, c] - sizes[g, c] : ends[g, c]] + sink
                if len(ids) == 0:
                    assert stats.counts[g, c] == 0
                    continue
                slot_k = controller.merged.k[2][0, g, sink + c].float()
                assert (slot_k - kv[ids, 0, g].float().mean(0)).abs().max() < 1e-2
                assert stats.counts[g, c] == len(ids)
        assert torch.equal(controller.merged.k[2][0, :, :sink], kv[:sink, 0].transpose(0, 1))
        assert torch.equal(controller.merged.k[2][0, :, sink + nlist : sink + nlist + window],
                           kv[prompt - window :, 0].transpose(0, 1))  # fmt: skip
        q = torch.randn(1, H, D, dtype=torch.float16, device=DEV)
        qg = q.reshape(HKV, H // HKV, D).float()
        bias = variants.merged_slot_bias(qg, stats.counts, stats.var_k, weight, 1 / math.sqrt(D))
        nonempty = stats.counts[:, None, :].expand_as(bias) > 0
        assert torch.allclose(bias[nonempty] >= stats.counts.log()[:, None, :].expand_as(bias)[nonempty],
                              torch.ones_like(bias[nonempty], dtype=torch.bool))  # fmt: skip


# ---- the real model (Llama-3.1-8B-Instruct) ----

PROMPT = ('The quick brown fox jumps over the lazy dog. ' * 4 + 'In a distant galaxy, a small robot named Ada '
          'repaired the solar arrays of a research station every morning before the storms arrived. ') * 6


@pytest.fixture(scope='module')
def models() -> tuple[object, object, torch.Tensor]:
    if not LLAMA31:
        pytest.skip('LLAMA31_PATH is not set')
    from transformers import AutoTokenizer
    from transformers import LlamaForCausalLM as HFLlama

    from clusterkv.clusterkv_models.llama import LlamaForCausalLM

    tok = AutoTokenizer.from_pretrained(LLAMA31)
    ids = tok(PROMPT, return_tensors='pt').input_ids.to(DEV)
    hf = HFLlama.from_pretrained(LLAMA31, torch_dtype=torch.float16, attn_implementation='eager').to(DEV).eval()
    with DEV:
        ckv = LlamaForCausalLM.from_pretrained(LLAMA31, device_map=DEV, torch_dtype=torch.float16).eval()
    return hf, ckv, ids


def hf_steps(hf: object, ids: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """HF greedy decoding: the logits of the prompt's last position and of every step, and the tokens."""
    out = hf(input_ids=ids, use_cache=True)
    logits, past = [out.logits[0, -1].float()], out.past_key_values
    tokens = [out.logits[0, -1].argmax()]
    for _ in range(steps):
        out = hf(input_ids=tokens[-1].view(1, 1), past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits.append(out.logits[0, -1].float())
        tokens.append(out.logits[0, -1].argmax())
    return torch.stack(logits), torch.stack(tokens)


def ckv_steps(ckv: object, ids: torch.Tensor, tokens: torch.Tensor, batch: int = 1, **init: object) -> torch.Tensor:
    """ClusterKV teacher-forced on HF's tokens: logits [steps + 1, batch, vocab]."""
    ckv.model.controller = None
    ckv.model.controllers = None
    torch.cuda.empty_cache()
    settings = dict(nlist=16, niter=10, max_seq_len=ids.shape[1] + 64, token_budget=128, dtype=torch.float16,
                    device=DEV, full=False, sink=16, window=320, window_nlist=8, offload=False, kmeans_seed=0)
    ckv.clusterkv_init(**(settings | init | {'batch_size': batch}))
    hidden = ckv.model(input_ids=ids)[0]
    logits = [ckv.lm_head(hidden[:, -1]).float().expand(batch, -1)]
    if batch > 1:
        ckv.clusterkv_tile()
    for t in tokens[:-1]:
        logits.append(ckv(input_ids=t.view(1, 1).expand(batch, 1).contiguous()).logits[:, -1].float())
    return torch.stack(logits)


@torch.inference_mode()
def test_full_matches_hf(models: tuple[object, object, torch.Tensor]) -> None:
    """Upstream's full decode counts the current token twice: the prefill logits match HF closely and the greedy
    tokens agree; with exact_rows every step matches HF up to fp16 rounding."""
    hf, ckv, ids = models
    reference, tokens = hf_steps(hf, ids, 8)
    logits = ckv_steps(ckv, ids, tokens, full=True, token_budget=ids.shape[1] + 64)[:, 0]
    print('full (upstream rows) max |logit diff| per step', (logits - reference).abs().amax(-1).tolist())
    assert (logits[0] - reference[0]).abs().max() < 0.1
    assert torch.equal(logits.argmax(-1), reference.argmax(-1))
    exact = ckv_steps(ckv, ids, tokens, full=True, token_budget=ids.shape[1] + 64, exact_rows=True)[:, 0]
    print('full (exact rows) max |logit diff| per step', (exact - reference).abs().amax(-1).tolist())
    assert torch.equal(exact.argmax(-1), reference.argmax(-1))
    assert (exact - reference).abs().max() < 0.5


@torch.inference_mode()
def test_clusterkv_selecting_every_key_matches_hf(models: tuple[object, object, torch.Tensor]) -> None:
    """token_budget = prompt - sink + 1: every prompt key is selected from the second step on (sparse path)."""
    hf, ckv, ids = models
    reference, tokens = hf_steps(hf, ids, 8)
    logits = ckv_steps(ckv, ids, tokens, token_budget=ids.shape[1] - 16 + 1)[:, 0]
    print('clusterkv every key (upstream rows) top-1 agreement',
          (logits.argmax(-1) == reference.argmax(-1)).float().mean().item(),
          'max |logit diff| per step', (logits - reference).abs().amax(-1).tolist())
    exact = ckv_steps(ckv, ids, tokens, token_budget=ids.shape[1] - 16 + 1, exact_rows=True)[:, 0]
    print('clusterkv every key (exact rows) max |logit diff| per step', (exact - reference).abs().amax(-1).tolist())
    assert torch.equal(exact.argmax(-1), reference.argmax(-1))
    assert (exact - reference).abs().max() < 0.5


@torch.inference_mode()
@pytest.mark.parametrize('options', [{}, {'score': 'variance'}, {'replace': 'mp'}, {'merge_weight': 0.0},
                                     {'merge_weight': 1.0}, {'full': True, 'token_budget': 1024},
                                     {'offload': True}, {'offload': True, 'pin_exact': True}])  # fmt: skip
def test_batch_of_identical_requests_matches_batch_one(models: tuple[object, object, torch.Tensor],
                                                       options: dict) -> None:  # fmt: skip
    """The sequences of a tiled batch decode identically, and like batch 1 (a separate run: k-means' centroid updates
    use float atomics, so the clusters of two runs may differ slightly)."""
    hf, ckv, ids = models
    _, tokens = hf_steps(hf, ids, 6)
    one = ckv_steps(ckv, ids, tokens, **options)[:, 0]
    three = ckv_steps(ckv, ids, tokens, batch=3, **options)
    assert torch.isfinite(three).all()
    for b in range(1, 3):
        if options.get('offload'):  # the recall assigns swap slots with atomics: the same rows, another order
            assert torch.equal(three[:, b].argmax(-1), three[:, 0].argmax(-1))
            print(options, 'offload batch rows max |logit diff|', (three[:, b] - three[:, 0]).abs().max().item())
        else:
            assert torch.equal(three[:, b], three[:, 0])
    print(options, 'B=3 vs B=1: top-1 agreement', (three[:, 0].argmax(-1) == one.argmax(-1)).float().mean().item(),
          'max |logit diff|', (three[:, 0] - one).abs().max().item())


@torch.inference_mode()
@pytest.mark.parametrize('options', [{'score': 'variance'}, {'replace': 'mp'}, {'replace': 'mpvar'},
                                     {'merge_weight': 0.0}, {'merge_weight': 1.0}])  # fmt: skip
def test_options_run_on_llama31(models: tuple[object, object, torch.Tensor], options: dict) -> None:
    """The options decode with finite logits; the agreement of their top-1 with HF is printed (not asserted)."""
    hf, ckv, ids = models
    reference, tokens = hf_steps(hf, ids, 8)
    logits = ckv_steps(ckv, ids, tokens, merge_window=16, **options)[:, 0]
    assert torch.isfinite(logits).all()
    print(options, 'top-1 agreement with HF', (logits.argmax(-1) == reference.argmax(-1)).float().mean().item())


@torch.inference_mode()
def test_exact_pinning_gives_the_same_offload_decode(models: tuple[object, object, torch.Tensor]) -> None:
    hf, ckv, ids = models
    host = []
    for pin_exact in (False, True):
        ckv_steps(ckv, ids, ids[0, :0], offload=True, pin_exact=pin_exact)  # prefill only
        torch.cuda.synchronize()
        controller = ckv.model.controller
        assert all(t.is_pinned() for t in controller.kv_cache_cpu[2:])
        host.append(torch.stack([t[: ids.shape[1]] for t in controller.kv_cache_cpu[2:]]))
    assert torch.equal(host[0], host[1])
