"""Decode latency and memory of ClusterKV and the YUI-KV options on one long prompt, at batch 1 and batch B.

Timing as YUI-KV's decode benchmarks (and ``ckv_perf.py`` of the reproduction): one prefill, 4 warmup steps, then
``--repeats`` runs of ``--steps`` steps with the next token kept on the GPU and a sync before and after; the median
run gives ms per step (tokens/s = B * 1000 / ms). Fewer than 320 tokens are generated, so ClusterKV never clusters
generated tokens. A batch of B > 1 decodes B identical requests: the prompt is prefilled once at batch 1 and the
controller state is copied to the other B - 1 controllers (``clusterkv_tile``), as YUI-KV tiles one prefilled cache.

Recorded per row and batch:
- ``ms_per_token`` (median), ``tokens_per_s``, the runs;
- ``prefill_s`` (wall clock, synced) and the GPU peak of the prefill (``prefill_peak_bytes``);
- the build time: ``build_ms`` is the sum of the GPU time of every ``build_cluster`` call (and, with merge, of every
  compaction) measured by CUDA events on the stream it runs on. Upstream builds on a side stream that overlaps the
  prefill, so that sum includes waiting for the prefill kernels; ``--sync_build`` repeats the prefill with the build
  on the default stream, where the same events give the actual build time (``build_sync_ms``), and its wall clock
  (``prefill_sync_s``). The increase of ``prefill_s`` over full's is the cost the overlapped build adds;
- memory after the prefill (and the tiling): every tensor the controllers hold by category and device (KV on the GPU,
  KV in pinned host memory, cluster index, merged slots), the GPU peak of the decode (reset after the prefill), host
  RSS and its peak;
- a batch that does not fit is recorded with ``oom`` (the message) and the bytes it tried to allocate.

usage: python efficiency/bench_yui.py --model PATH --tokens FILE --out OUT.json [--rows ...] [--batches 1,8]
       FILE is a JSON with ``input_ids`` (and ``sha256``); its first ``--context`` ids are the prompt.
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import torch

import clusterkv.clusterkv_models.ClusterKVAttention as attn_module
from clusterkv.clusterkv_models.llama import LlamaForCausalLM
from clusterkv.clusterkv_utils.yui_ext import MergedCache

# row name -> clusterkv_init arguments (budget / offload / YUI-KV options)
ROWS: dict[str, dict[str, Any]] = {
    'full': {'full': True},
    'clusterkv': {},
    'offload': {'offload': True},
    'offload_exact': {'offload': True, 'pin_exact': True},  # the same, host KV pinned at its size
    'var': {'score': 'variance'},
    'merge0': {'merge_weight': 0.0},
    'merge1': {'merge_weight': 1.0},
    'mp': {'replace': 'mp'},
    'varmp': {'score': 'variance', 'replace': 'mp'},
    'varmpvar': {'score': 'variance', 'replace': 'mpvar'},
}
CATEGORY = {
    'kv_cache': 'kv', 'kv_cache_cpu': 'kv',
    'centroids': 'index', 'cluster_size': 'index', 'cluster_size_ps': 'index', 'cluster_key_indices': 'index',
    'labels': 'index', 'stats': 'index',
    'g2c': 'offload_meta', 'c2g': 'offload_meta', 'is_in_cache': 'offload_meta', 'is_in_topk': 'offload_meta',
    'swap_out_indices': 'offload_meta', 'swap_in_indices': 'offload_meta', 'swap_out_count': 'offload_meta',
    'swap_in_count': 'offload_meta',
}  # fmt: skip

EVENTS: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []


def timed(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap fn so that every call records CUDA events on the current stream (the stream the build runs on)."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream())
        out = fn(*args, **kwargs)
        end.record(torch.cuda.current_stream())
        EVENTS.append((start, end))
        return out

    return wrapper


attn_module.build_cluster = timed(attn_module.build_cluster)
MergedCache.compact = timed(MergedCache.compact)


def status_mib(field: str) -> float | None:
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(field + ':'):
            return int(line.split()[1]) / 1024
    return None


def reset_peak_rss() -> None:
    try:
        Path('/proc/self/clear_refs').write_text('5')
    except OSError:
        pass


def host(prefix: str) -> dict[str, float | None]:
    return {f'{prefix}rss_mib': status_mib('VmRSS'), f'{prefix}rss_peak_mib': status_mib('VmHWM')}


def controller_storage(controllers: list[Any]) -> dict[str, Any]:
    """Bytes of every tensor the controllers hold, by category and device (storages counted once)."""
    seen: set[int] = set()
    totals: dict[str, int] = {}
    pinned: list[int] = []
    exact = {t.data_ptr() for c in controllers for t in getattr(c, '_registered', [])}  # pinned at their size

    def walk(obj: Any, key: str) -> None:
        if isinstance(obj, torch.Tensor):
            storage = obj.untyped_storage()
            if storage.data_ptr() in seen or storage.nbytes() == 0:
                return
            seen.add(storage.data_ptr())
            name = f'{key}_{obj.device.type}_bytes'
            totals[name] = totals.get(name, 0) + storage.nbytes()
            if obj.device.type == 'cpu' and obj.is_pinned():
                pinned.append(-storage.nbytes() if storage.data_ptr() in exact else storage.nbytes())
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                walk(item, key)
        elif hasattr(obj, '__dataclass_fields__'):
            for field in obj.__dataclass_fields__:
                walk(getattr(obj, field), key)

    for controller in controllers:
        for name, value in vars(controller).items():
            if name == 'merged' and value is not None:
                walk([value.k, value.v], 'merged_kv')
                walk([value.bias, value.counts, value.var], 'merged_meta')
            else:
                walk(value, CATEGORY.get(name, 'other'))
    totals['pinned_bytes'] = sum(abs(b) for b in pinned)
    # PyTorch's pinned allocator rounds every block up to a power of two; cudaHostRegister pins the exact size
    totals['pinned_reserved_est_bytes'] = sum(-b if b < 0 else 2 ** math.ceil(math.log2(b)) for b in pinned)
    return totals


def build_ms() -> float:
    torch.cuda.synchronize()
    total = sum(s.elapsed_time(e) for s, e in EVENTS)
    EVENTS.clear()
    return total


def prefill(model: LlamaForCausalLM, ids: torch.Tensor) -> torch.Tensor:
    """Prefill at batch 1 (first controller); the logits of the last position only."""
    hidden = model.model(input_ids=ids)[0]
    token = model.lm_head(hidden[:, -1:, :]).argmax(dim=-1)
    del hidden
    return token


def step(model: LlamaForCausalLM, token: torch.Tensor) -> torch.Tensor:
    return model(input_ids=token).logits[:, -1, :].argmax(dim=-1, keepdim=True)


def init(model: LlamaForCausalLM, args: argparse.Namespace, row: str, batch: int, **extra: Any) -> None:
    options = dict(ROWS[row]) | extra
    full = options.pop('full', False)
    offload = options.pop('offload', False)
    total = args.warmup + args.repeats * args.steps + 8
    model.model.controller = None
    model.model.controllers = None
    torch.cuda.empty_cache()
    model.clusterkv_init(
        nlist=args.nlist, niter=args.niter, max_seq_len=args.context + total + 512,
        token_budget=args.context + total + 512 if full else args.budget, dtype=torch.float16,
        device=torch.device('cuda:0'), full=full, sink=args.sink, window=args.window, window_nlist=8, offload=offload,
        batch_size=batch, max_new_tokens=total + 8, merge_window=args.merge_window, kmeans_seed=0, **options,
    )  # fmt: skip


def run(model: LlamaForCausalLM, ids: torch.Tensor, args: argparse.Namespace, row: str, batch: int) -> dict[str, Any]:
    rec: dict[str, Any] = {}
    EVENTS.clear()
    reset_peak_rss()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    token = prefill(model, ids)
    torch.cuda.synchronize()
    rec['prefill_s'] = time.perf_counter() - t0
    rec['prefill_peak_bytes'] = torch.cuda.max_memory_allocated()
    rec['build_ms'] = build_ms()
    rec.update(host('prefill_'))
    if batch > 1:
        t0 = time.perf_counter()
        model.clusterkv_tile()
        rec['tile_s'] = time.perf_counter() - t0
        token = token.expand(batch, -1).contiguous()
    controllers = model.model.controllers or [model.model.controller]
    rec['after_prefill_bytes'] = torch.cuda.memory_allocated()
    rec.update(controller_storage(controllers))
    torch.cuda.reset_peak_memory_stats()
    reset_peak_rss()
    for _ in range(args.warmup):
        token = step(model, token)
    runs = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.steps):
            token = step(model, token)
        torch.cuda.synchronize()
        runs.append(1000 * (time.perf_counter() - t0) / args.steps)
    rec['ms_runs'], rec['ms_per_token'] = runs, statistics.median(runs)
    rec['tokens_per_s'] = batch * 1000 / rec['ms_per_token']
    rec['decode_peak_bytes'] = torch.cuda.max_memory_allocated()
    rec.update(host(''))
    return rec


def sync_build(model: LlamaForCausalLM, ids: torch.Tensor, args: argparse.Namespace, row: str) -> dict[str, Any]:
    """The prefill again with the build on the default stream: the actual build time and the prefill wall clock."""
    init(model, args, row, 1, overlap_build=False)
    EVENTS.clear()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    prefill(model, ids)
    torch.cuda.synchronize()
    return {'prefill_sync_s': time.perf_counter() - t0, 'build_sync_ms': build_ms(), 'build_sync_calls': None}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True, help='Llama checkpoint directory')
    parser.add_argument('--tokens', required=True, help='JSON with input_ids (and sha256)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--context', type=int, default=131072)
    parser.add_argument('--rows', default=','.join(ROWS))
    parser.add_argument('--batches', default='1,8')
    parser.add_argument('--budget', type=int, default=1024)
    parser.add_argument('--nlist', type=int, default=200)
    parser.add_argument('--niter', type=int, default=20)
    parser.add_argument('--sink', type=int, default=16)
    parser.add_argument('--window', type=int, default=320)
    parser.add_argument('--merge_window', type=int, default=64)
    parser.add_argument('--warmup', type=int, default=4)
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--sync_build', action='store_true', help='also time the build on the default stream')
    args = parser.parse_args()
    torch.set_default_dtype(torch.float16)
    data = json.loads(Path(args.tokens).read_text())
    ids = torch.tensor(data['input_ids'][: args.context], device='cuda:0')[None]
    assert ids.shape[1] == args.context, f'{args.tokens} has {ids.shape[1]} ids < {args.context}'
    reset_peak_rss()
    with torch.device('cuda:0'):
        model = LlamaForCausalLM.from_pretrained(args.model, device_map='cuda:0', torch_dtype=torch.float16)
    env = {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(), 'weights_bytes': torch.cuda.memory_allocated(),
           'model': args.model, 'prompt': f'tokens:{Path(args.tokens).name}:{str(data.get("sha256", ""))[:12]}'}  # fmt: skip
    out = Path(args.out)
    results: list[dict[str, Any]] = json.loads(out.read_text()) if out.exists() else []
    for batch in [int(b) for b in args.batches.split(',')]:
        for row in args.rows.split(','):
            rec: dict[str, Any] = dict(name=f'{row}_B{batch}', row=row, batch=batch, context=args.context,
                                       budget=None if row == 'full' else args.budget, nlist=args.nlist, sink=args.sink,
                                       merge_window=args.merge_window if row.startswith('merge') else None,
                                       warmup=args.warmup, steps=args.steps, repeats=args.repeats, **env)  # fmt: skip
            try:
                init(model, args, row, batch)
                rec['after_init_bytes'] = torch.cuda.memory_allocated()
                rec.update(run(model, ids, args, row, batch))
                if args.sync_build and batch == 1 and row not in ('full', 'merge0', 'merge1'):
                    rec.update(sync_build(model, ids, args, row))
            except torch.OutOfMemoryError as error:
                rec['oom'] = str(error).split('\n')[0][:300]
            except Exception as error:  # noqa: BLE001  (recorded; the next row still runs)
                rec['error'] = f'{type(error).__name__}: {str(error)[:300]}'
            model.model.controller = None
            model.model.controllers = None
            torch.cuda.empty_cache()
            results.append(rec)
            print(json.dumps(rec), flush=True)
            out.write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
