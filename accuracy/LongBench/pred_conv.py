"""LongBench generation on prompts that are already converted (chat template applied and truncated), for the
YUI-KV ablation: full, ClusterKV and ClusterKV with the YUI-KV options, all rows of one sample sharing one prefill.

Input: ``<data_dir>/lb_<task>/validation.jsonl`` with fields ``index``, ``input`` (the full prompt text, special
tokens included), ``answer_prefix``, ``outputs`` and ``length``. The prompt is tokenized without adding special
tokens; everything but its last token is prefilled with dense attention (in chunks), and every row then decodes
greedily from the last prompt token, so the first output token already goes through the row's attention. The
cache is cropped back to the prefill before each row. ClusterKV builds its clusters at the first sparse decode step
of a sample (upstream behavior) and the rows of the sample share them; the k-means seed is fixed.

Rows (``--rows``):
  full                  dense attention (upstream ``pred.py`` without ``--cluster``)
  clusterkv             upstream ClusterKV (``--cluster``), at every budget of ``--budgets``
  clusterkv+var         + variance score
  clusterkv+mp          + Multipole Attention's replacement of the dropped clusters
  clusterkv+var+mp      + variance score + replacement
  clusterkv+var+mpvar   + variance score + replacement with the variance term in its mass
  clusterkv+merge       merge of every cluster into one slot, lambda = 0 (no budget)
  clusterkv+var+merge   merge with the variance term in the slot logit, lambda = 1, capped by R (no budget)

Output: one JSON line per (task, sample, row, budget) with the prediction; scoring is done outside. Existing lines
of the output file are skipped, so an interrupted run resumes.

usage: python -m accuracy.LongBench.pred_conv --model_path PATH --data_dir DIR --tasks a,b --start 0 --count 50 \
           --out OUT.jsonl   (from the repository root)
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from accuracy import cluster_attention
from accuracy.patch import enable_attention_eval

# maximum new tokens per task (LongBench config/dataset2maxlen.json)
MAX_NEW_TOKENS = {'narrativeqa': 128, 'qasper': 128, 'multifieldqa_en': 64, 'gov_report': 512}
DEFAULT_MAX_NEW_TOKENS = 32  # hotpotqa, 2wikimqa, musique, triviaqa


@dataclass(frozen=True)
class Row:
    """One row of the ablation: the attention-module attributes it sets."""

    name: str
    cluster: bool = True
    score: str = 'centroid'
    replacement: str | None = None
    compress: str | None = None
    merge_weight: float = 0.0

    @property
    def uses_budget(self) -> bool:
        return self.cluster and self.compress is None


ROWS = {
    row.name: row
    for row in [
        Row('full', cluster=False),
        Row('clusterkv'),
        Row('clusterkv+var', score='variance'),
        Row('clusterkv+mp', replacement='mp'),
        Row('clusterkv+var+mp', score='variance', replacement='mp'),
        Row('clusterkv+var+mpvar', score='variance', replacement='mpvar'),
        Row('clusterkv+merge', compress='merge', merge_weight=0.0),
        Row('clusterkv+var+merge', compress='merge', merge_weight=1.0),
    ]
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model_path', required=True, help='a local snapshot of meta-llama/Llama-3.1-8B-Instruct')
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--tasks', required=True, help='comma-separated, without the lb_ prefix')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=50)
    parser.add_argument('--rows', default=','.join(ROWS))
    parser.add_argument('--budgets', default='256,1024', help='token budgets of ClusterKV (the sink included)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--dtype', choices=['bfloat16', 'float16'], default='bfloat16')
    parser.add_argument('--prefill_chunk', type=int, default=8192)
    # ClusterKV (upstream defaults of accuracy/patch.py)
    parser.add_argument('--sink', type=int, default=16)
    parser.add_argument('--nlist', type=int, default=400)
    parser.add_argument('--fit_iter', type=int, default=20)
    parser.add_argument('--dist_t', default='cosine')
    parser.add_argument('--kmeans_seed', type=int, default=0)
    parser.add_argument('--rmm_pool_gib', type=float, default=1.0, help='initial RMM pool of pylibraft (upstream: 1 GiB)')
    parser.add_argument('--rmm_pool_limit_gib', type=float, default=None,
                        help='upper bound of the RMM pool (default: none, the pool grows; upstream: the initial size)')
    # merge
    parser.add_argument('--merge_window', type=int, default=64, help='recent prompt keys kept exact by merge')
    return parser.parse_args(argv)


def cluster_args(args: argparse.Namespace) -> argparse.Namespace:
    """The arguments that accuracy.patch.enable_attention_eval reads (upstream parse_common_args)."""
    return argparse.Namespace(
        token_budget=max(map(int, args.budgets.split(','))), chunk_size=16, quest=False, sink=args.sink,
        cluster=True, head_sel='truc', balance=False, nlist=args.nlist, fit_iter=args.fit_iter, gqa_policy=None,
        dist_t=args.dist_t, cache_steps=0, topk_stat=False, kmeans_seed=args.kmeans_seed,
    )  # fmt: skip


def attention_modules(model: LlamaForCausalLM) -> list[Any]:
    return [layer.self_attn for layer in model.model.layers]


def set_row(model: LlamaForCausalLM, row: Row, budget: int | None, prompt_len: int, args: argparse.Namespace) -> None:
    """Configure every attention module for one row. Rows without clusters, and prompts shorter than the budget
    (upstream fallback), decode with dense attention."""
    for module in attention_modules(model):
        module.prompt_len = prompt_len
        if not row.cluster:
            module.token_budget = 2**62
        elif row.compress == 'merge':
            # merge needs nlist clustered keys outside the window; shorter prompts fall back to dense attention
            module.token_budget = args.sink + args.merge_window + args.nlist + 1
        else:
            assert budget is not None
            module.token_budget = budget
        module.cluster_score = row.score
        module.replacement = row.replacement
        module.compress = row.compress
        module.merge_weight = row.merge_weight
        module.merge_window = args.merge_window


def prefill(model: LlamaForCausalLM, ids: torch.Tensor, chunk: int) -> DynamicCache:
    """Dense prefill of ids (1, P) in chunks of at least 2 tokens (a 1-token chunk would take the decode path)."""
    cache = DynamicCache()
    bounds = list(range(0, ids.shape[1], chunk)) + [ids.shape[1]]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < 2:
        bounds.pop(-2)
    for lo, hi in zip(bounds, bounds[1:]):
        model(input_ids=ids[:, lo:hi], past_key_values=cache, use_cache=True, num_logits_to_keep=1)
    return cache


def eos_ids(model: LlamaForCausalLM, tokenizer: Any) -> set[int]:
    """The tokenizer's EOS and every EOS of the generation config (as YUI-KV's eval.prefill.eos_token_ids)."""
    configured = model.generation_config.eos_token_id
    configured = [] if configured is None else configured if isinstance(configured, list) else [configured]
    return {int(t) for t in [tokenizer.eos_token_id, *configured] if t is not None}


def greedy(model: LlamaForCausalLM, cache: DynamicCache, first: int, max_new: int, stop: set[int]) -> list[int]:
    token = torch.tensor([[first]], device=model.device)
    out: list[int] = []
    for _ in range(max_new):
        logits = model(input_ids=token, past_key_values=cache, use_cache=True, num_logits_to_keep=1).logits
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        if nxt in stop:
            break
        token = torch.tensor([[nxt]], device=model.device)
    return out


def merge_kv(model: LlamaForCausalLM, prompt_len: int, weight: float) -> dict[str, int]:
    """GPU KV bytes of merge after the prefill (dense layers in full, the others as slots) and of full."""
    config = model.config
    head_dim = config.hidden_size // config.num_attention_heads
    per_token = 2 * config.num_key_value_heads * head_dim * torch.finfo(model.dtype).bits // 8
    full = config.num_hidden_layers * prompt_len * per_token
    kept = 0
    for module in attention_modules(model):
        slots = getattr(module, 'merged_slots', None)
        if slots is None:  # dense layers (upstream: the first two)
            kept += prompt_len * per_token
        else:
            kept += (module.sink + module.merge_window) * per_token + slots.kv_bytes(weight)
    return {'kv_bytes': kept, 'full_kv_bytes': full}


def samples(path: Path, start: int, count: int) -> Iterator[dict[str, Any]]:
    with path.open() as f:
        for i, line in enumerate(f):
            if start <= i < start + count:
                yield {'row': i, **json.loads(line)}


@torch.inference_mode()
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(42)
    np.random.seed(42)
    rows = [ROWS[name] for name in args.rows.split(',')]
    budgets = [int(b) for b in args.budgets.split(',')]
    cluster_attention.MAX_POOL_SIZE = int(args.rmm_pool_gib * 2**30)
    cluster_attention.MAX_POOL_LIMIT = None if args.rmm_pool_limit_gib is None else int(args.rmm_pool_limit_gib * 2**30)
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = LlamaForCausalLM.from_pretrained(
        args.model_path, torch_dtype=dtype, device_map='cuda', attn_implementation='flash_attention_2'
    ).eval()
    enable_attention_eval('llama3.1', model, cluster_args(args))
    stop = eos_ids(model, tokenizer)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r['task'], r['row'], r['method'], r['budget']))
    gpu = torch.cuda.get_device_name()
    with out_path.open('a') as out:
        for task in args.tasks.split(','):
            for example in samples(Path(args.data_dir) / f'lb_{task}' / 'validation.jsonl', args.start, args.count):
                todo = [
                    (row, budget)
                    for row in rows
                    for budget in (budgets if row.uses_budget else [None])
                    if (task, example['row'], row.name, budget) not in done
                ]
                if not todo:
                    continue
                text = example['input'] + example.get('answer_prefix', '')
                ids = tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids.to(model.device)
                prompt_len = ids.shape[1] - 1
                cluster_attention.cluster_reset(model)
                t0 = time.perf_counter()
                cache = prefill(model, ids[:, :prompt_len], args.prefill_chunk)
                prefill_s = time.perf_counter() - t0
                max_new = MAX_NEW_TOKENS.get(task, DEFAULT_MAX_NEW_TOKENS)
                for row, budget in todo:
                    cache.crop(prompt_len)
                    set_row(model, row, budget, prompt_len, args)
                    for module in attention_modules(model):
                        module.merged_slots = None  # rebuilt per row (cheap); the clusters are shared
                    t0 = time.perf_counter()
                    output = greedy(model, cache, int(ids[0, -1]), max_new, stop)
                    record = {
                        'task': task, 'row': example['row'], 'index': example.get('index'), 'method': row.name,
                        'budget': budget, 'pred': tokenizer.decode(output, skip_special_tokens=True),
                        'answers': example['outputs'], 'prompt_tokens': int(ids.shape[1]), 'new_tokens': len(output),
                        'decode_s': time.perf_counter() - t0, 'prefill_s': prefill_s, 'gpu': gpu,
                        'dense_fallback': row.cluster and prompt_len + 1 < attention_modules(model)[-1].token_budget,
                    }  # fmt: skip
                    if row.compress == 'merge' and not record['dense_fallback']:
                        record.update(merge_kv(model, prompt_len, row.merge_weight))
                    out.write(json.dumps(record, ensure_ascii=False) + '\n')
                    out.flush()
                del cache
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
