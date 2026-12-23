"""GPU tests of the accuracy path on Llama-3.1-8B-Instruct (skipped without CUDA or the model).

Environment: LLAMA31_PATH (a local snapshot of meta-llama/Llama-3.1-8B-Instruct); LONGBENCH_CONV_DIR (the converted
LongBench data, for the harness smoke test only).

- upstream full and upstream ClusterKV (with a budget that selects every key) against Hugging Face's Llama-3.1:
  logits and top-1 over several decode steps (transformers 4.45 computes Llama-3.1's llama3 RoPE scaling in
  LlamaAttention.rotary_emb, which ClusterKV's decode path calls);
- the options at that budget: the replacement adds nothing, the variance score selects the same keys;
- the seeded k-means is deterministic, and it runs at the longest LongBench prompts (31.5K keys, 400 clusters)
  with the RMM pool that cluster_reset sets up;

The model runs in float32 with SDPA here. ClusterKV's decode path computes attention with plain matrix products over
the keys in cluster order, so in bfloat16 it differs from FlashAttention-2 by rounding alone; on this prompt that was
a mean |logit difference| of 0.056 and a maximum of 0.76 with the same top-1 at every step (job 158013), too loose
to tell a bug from rounding. In float32 the same comparison is tight. The bf16 run path is exercised end to end by
tests/test_pred_conv_gpu.py.
- (tests/test_pred_conv_gpu.py) the LongBench harness runs every row on one sample.
"""

import argparse
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or 'LLAMA31_PATH' not in os.environ, reason='needs CUDA and LLAMA31_PATH'
)

STEPS, SINK, NLIST = 6, 16, 16


def prompt_ids(tokenizer) -> torch.Tensor:  # noqa: ANN001
    facts = ' '.join(f'The code of locker {i} is {(i * 7919) % 1000:03d}.' for i in range(60))
    messages = [{'role': 'user', 'content': f'{facts}\n\nWhat is the code of locker 37? Answer with the code only.'}]
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids.cuda()


def run_steps(model, ids: torch.Tensor, tokens: list[int] | None = None) -> tuple[torch.Tensor, list[int]]:  # noqa: ANN001
    """Prefill ids[:, :-1], then decode from the last prompt token for STEPS steps (teacher-forced on ``tokens``
    when given); returns the logits (STEPS, vocab) in float32 and the greedy tokens."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    model(input_ids=ids[:, :-1], past_key_values=cache, use_cache=True, num_logits_to_keep=1)
    token, logits, greedy = ids[:, -1:], [], []
    for step in range(STEPS):
        out = model(input_ids=token, past_key_values=cache, use_cache=True, num_logits_to_keep=1).logits[0, -1]
        logits.append(out.float())
        greedy.append(int(out.argmax()))
        nxt = tokens[step] if tokens is not None else greedy[-1]
        token = torch.tensor([[nxt]], device=ids.device)
    return torch.stack(logits), greedy


@pytest.fixture(scope='module')
def setup():  # noqa: ANN201
    from transformers import AutoTokenizer, LlamaForCausalLM

    from accuracy import cluster_attention
    from accuracy.LongBench import pred_conv
    from accuracy.patch import enable_attention_eval

    path = os.environ['LLAMA31_PATH']
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = LlamaForCausalLM.from_pretrained(
        path, torch_dtype=torch.float32, device_map='cuda', attn_implementation='sdpa'
    ).eval()
    assert model.config.rope_scaling['rope_type'] == 'llama3'
    ids = prompt_ids(tokenizer)
    with torch.inference_mode():
        reference, tokens = run_steps(model, ids)  # Hugging Face, before ClusterKV patches the attention
    args = pred_conv.parse_args(['--model_path', path, '--data_dir', '-', '--tasks', '-', '--out', '-',
                                 '--sink', str(SINK), '--nlist', str(NLIST)])  # fmt: skip
    enable_attention_eval('llama3.1', model, pred_conv.cluster_args(args))
    return model, tokenizer, ids, reference, tokens, args, cluster_attention, pred_conv


def patched_steps(setup, row: str, budget: int | None) -> torch.Tensor:  # noqa: ANN001
    model, _, ids, _, tokens, args, cluster_attention, pred_conv = setup
    cluster_attention.cluster_reset(model)
    with torch.inference_mode():
        # prefill (dense) first, then configure the row with the true prompt length, as pred_conv does
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache()
        model(input_ids=ids[:, :-1], past_key_values=cache, use_cache=True, num_logits_to_keep=1)
        pred_conv.set_row(model, pred_conv.ROWS[row], budget, ids.shape[1] - 1, args)
        token, logits = ids[:, -1:], []
        for step in range(STEPS):
            out = model(input_ids=token, past_key_values=cache, use_cache=True, num_logits_to_keep=1).logits[0, -1]
            logits.append(out.float())
            token = torch.tensor([[tokens[step]]], device=ids.device)
    return torch.stack(logits)


def test_full_matches_huggingface(setup) -> None:  # noqa: ANN001
    reference = setup[3]
    logits = patched_steps(setup, 'full', None)
    assert torch.equal(logits, reference)


@pytest.mark.parametrize('row', ['clusterkv', 'clusterkv+var', 'clusterkv+mp', 'clusterkv+var+mpvar'])
def test_clusterkv_selecting_every_key_matches_huggingface(setup, row: str) -> None:  # noqa: ANN001
    """With token_budget = prompt length every clustered key is selected: dense attention up to float32 rounding
    (keys in cluster order, plain matrix products instead of SDPA), and the replacement has nothing to add."""
    ids, reference = setup[2], setup[3]
    logits = patched_steps(setup, row, ids.shape[1] - 1)
    diff = (logits - reference).abs()
    print(f'{row}: max |logit diff| {diff.max():.6f}, mean {diff.mean():.7f}')
    assert torch.equal(logits.argmax(-1), reference.argmax(-1))
    assert diff.mean() < 2e-3 and diff.max() < 2e-2


def test_options_at_full_budget_match_upstream_clusterkv(setup) -> None:  # noqa: ANN001
    budget = setup[2].shape[1] - 1
    upstream = patched_steps(setup, 'clusterkv', budget)
    for row in ['clusterkv+mp', 'clusterkv+var+mp']:
        diff = (patched_steps(setup, row, budget) - upstream).abs().max()
        print(f'{row} - clusterkv: max |logit diff| {diff:.6f}')
        assert diff < 2e-2, row


def test_sparse_rows_run_and_differ(setup) -> None:  # noqa: ANN001
    """At a small budget every row decodes finite logits, and the options change them."""
    out = {row: patched_steps(setup, row, 64) for row in ['clusterkv', 'clusterkv+var', 'clusterkv+mp',
                                                           'clusterkv+merge', 'clusterkv+var+merge']}  # fmt: skip
    for row, logits in out.items():
        assert torch.isfinite(logits).all(), row
    assert not torch.equal(out['clusterkv'], out['clusterkv+mp'])
    assert not torch.equal(out['clusterkv+merge'], out['clusterkv+var+merge'])


def test_seeded_kmeans_is_deterministic(setup) -> None:  # noqa: ANN001
    model, _, _, _, _, _, cluster_attention, _ = setup
    module = model.model.layers[5].self_attn
    gen = torch.Generator(device='cuda').manual_seed(0)
    keys = torch.randn(1, 8, 3000, 128, device='cuda', generator=gen)
    first = cluster_attention.build_cluster(keys, NLIST, False, module.cluster_params, 4, None)
    second = cluster_attention.build_cluster(keys, NLIST, False, module.cluster_params, 4, None)
    # identical assignment; the centroids only up to the float32 summation order of raft's atomic centroid update
    assert torch.equal(first[1], second[1]) and torch.equal(first[3], second[3])
    assert torch.allclose(first[0], second[0], rtol=0, atol=1e-5)


def test_kmeans_runs_at_the_longest_prompts(setup) -> None:  # noqa: ANN001
    """31.5K clustered keys x 8 KV heads, 400 clusters, 20 iterations (the narrativeqa / gov_report prompts): with
    upstream's capped pool (initial = maximum) pylibraft raised 'Maximum pool size exceeded' there (jobs 158014,
    158082, 158083, at 2 GiB); cluster_reset now lets the pool grow from its initial size."""
    import rmm
    from pylibraft.cluster import KMeansParams

    model, _, _, _, _, _, cluster_attention, _ = setup
    assert cluster_attention.MAX_POOL_LIMIT is None
    cluster_attention.cluster_reset(model)
    rmm.statistics.enable_statistics()
    gen = torch.Generator(device='cuda').manual_seed(1)
    keys = torch.randn(1, 8, 31500, 128, device='cuda', generator=gen, dtype=torch.bfloat16)
    params = KMeansParams(n_clusters=400, max_iter=20, metric='cosine', seed=0)
    centroids, indices, _, sizes, _ = cluster_attention.build_cluster(keys, 400, False, params, 4, None)
    peak = rmm.statistics.get_statistics().peak_bytes
    print(f'RMM peak during k-means: {peak / 2**30:.2f} GiB (initial pool {cluster_attention.MAX_POOL_SIZE / 2**30:.0f} GiB)')
    assert centroids.shape == (1, 32, 400, 128) and indices.shape == (8, 31500)
    assert int(sizes[0].sum()) == 31500


def test_cluster_args_follow_upstream_defaults() -> None:
    from accuracy.LongBench import pred_conv
    from accuracy.patch import parse_common_args

    upstream = parse_common_args(argparse.ArgumentParser()).parse_args(['--model', 'llama3.1-8b-chat-32k'])
    ours = pred_conv.cluster_args(pred_conv.parse_args(['--model_path', '-', '--data_dir', '-', '--tasks', '-',
                                                        '--out', '-']))  # fmt: skip
    for key in ['sink', 'nlist', 'fit_iter', 'head_sel', 'balance', 'gqa_policy', 'dist_t']:
        assert getattr(ours, key) == getattr(upstream, key), key
