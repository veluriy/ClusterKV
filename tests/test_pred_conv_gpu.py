"""GPU smoke test of accuracy/LongBench/pred_conv.py (LLAMA31_PATH, LONGBENCH_CONV_DIR; skipped without them).

In its own module so that the model of test_accuracy_gpu.py is not resident at the same time."""

import json
import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or 'LLAMA31_PATH' not in os.environ, reason='needs CUDA and LLAMA31_PATH'
)


@pytest.mark.skipif('LONGBENCH_CONV_DIR' not in os.environ, reason='needs LONGBENCH_CONV_DIR')
def test_harness_smoke(tmp_path: Path) -> None:
    """pred_conv end to end on one triviaqa sample (all rows, budgets 256 and 1024), resumable."""
    from accuracy.LongBench import pred_conv

    out = tmp_path / 'smoke.jsonl'
    argv = ['--model_path', os.environ['LLAMA31_PATH'], '--data_dir', os.environ['LONGBENCH_CONV_DIR'],
            '--tasks', 'triviaqa', '--start', '0', '--count', '1', '--out', str(out)]  # fmt: skip
    pred_conv.main(argv)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(records) == 1 + 5 * 2 + 2
    for r in records:
        assert not r['dense_fallback'] and r['new_tokens'] > 0, r
        if 'merge' in r['method']:
            assert 0 < r['kv_bytes'] < r['full_kv_bytes']
    print({(r['method'], r['budget']): r['pred'][:40] for r in records})
    pred_conv.main(argv)  # everything is done: nothing is added
    assert len(out.read_text().splitlines()) == len(records)
