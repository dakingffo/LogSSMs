from types import SimpleNamespace

import pytest
import torch

from experiment.utils.cpu_replay.flashstates import FlashReplay
from experiment.utils.cpu_replay.flashstates.source import sources


@pytest.fixture
def case():
    try:
        list(sources(download=False))
    except FileNotFoundError:
        pytest.skip("Set FLASHSTATES_SOURCE or populate the pinned CPU replay source cache")
    return {
        "model": {"name": "Qwen3.5-4B", "attention_layers": 8, "linear_layers": 24},
        "tp_size": 2,
        "cache_bytes_per_rank": 64 * 9 * 2**20,
        "max_seq_len": 262144,
        "max_prefill_tokens": 8192,
        "max_running_requests": 64,
    }


def record(index, tokens, parent=None, session=0, output=45):
    return {
        "uid": str(index),
        "prompt_token_ids": SimpleNamespace(tensor=lambda: torch.tensor(tokens, dtype=torch.int32)),
        "parent": parent,
        "tree_id": session,
        "t": index * 2,
        "api_time": 1,
        "dispatch_index": index,
        "output_cap": output,
        "generated_token_ids": list(range(5000, 5000 + output)),
    }


def test_frontier_inherits_actual_parent_output(case):
    prefix = list(range(600))
    parent = record(0, prefix)
    continuation = record(1, prefix + parent["generated_token_ids"] + [100], parent="0")
    rewrite = record(2, [5000] + prefix, parent="1")
    driver = FlashReplay(case, [parent, continuation, rewrite], 1)
    stats = driver.run()
    assert stats["blocks"] == 64
    assert stats["block_bytes"] == 9 * 2**20
    assert stats["frontier_hits"] == 1
    # The last sampled token has no computed state yet.
    assert driver.hits == {"0": 0, "1": 644, "2": 0}


def test_fcfs_preemption_preserves_initial_hits(case):
    case["cache_bytes_per_rank"] = 30 * 9 * 2**20
    rows = [record(i, [i] * 1152, session=i, output=1155) for i in range(5)]
    driver = FlashReplay(case, rows, 3)
    stats = driver.run()
    assert stats["preemptions"] > 0
    assert stats["preemption_replay_tokens"] > 0
    assert stats["evicted_blocks"] > 0
    assert len(driver.client.finished) == len(rows)
    assert driver.hits == {row["uid"]: 0 for row in rows}


def test_flashstates_source_digest_checked_before_loading(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASHSTATES_SOURCE", str(tmp_path))
    (tmp_path / "v1").mkdir()
    (tmp_path / "v1/kv_cache_interface.py").write_text("raise RuntimeError()")
    with pytest.raises(ValueError, match="does not match FlashStates"):
        list(sources(download=False))
