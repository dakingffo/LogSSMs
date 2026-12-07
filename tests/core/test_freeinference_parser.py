import hashlib
import io
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from datasets import parser
from datasets.parser import BlockPrompt, load_replay_history, replay_history_prefix
from experiment.utils.cpu_replay.scheduler import make_manager


ROOT = Path(__file__).resolve().parents[2]
TRACE = ROOT / "datasets/freeinference/2026-09-01.jsonl.zst"


def test_freeinference_real_trace():
    history = load_replay_history(TRACE, session_limit=4, max_context=262144)
    again = load_replay_history("freeinference_agentic_trace", session_limit=4, max_context=262144)
    assert history.path == again.path == TRACE
    assert history.sha256() == again.sha256() == hashlib.sha256(TRACE.read_bytes()).hexdigest()

    by_uid = {}
    first_prompts = {}
    shared_sessions = set()
    assert len(history.requests) == len(again.requests)
    for i, (record, repeated) in enumerate(zip(history.requests, again.requests)):
        prompt = record["prompt_token_ids"]
        assert isinstance(prompt, BlockPrompt)
        assert prompt.block_size == 16
        assert len(prompt) == len(prompt.blocks) * 16
        output = record["generated_token_ids"]
        assert 1 <= len(output) == record["output_cap"] <= 1024
        assert len(prompt) + len(output) <= 262144
        assert record["ignore_eos"]
        assert all(0 < token < 2**31 and token != 248046 for token in output)
        assert record["t"] >= 0
        assert record["dispatch_index"] == i
        assert record["uid"] == repeated["uid"]
        assert prompt.blocks == repeated["prompt_token_ids"].blocks
        assert output == repeated["generated_token_ids"]

        tree_id = record["tree_id"]
        if tree_id not in first_prompts:
            assert record["t"] == 0
            first_prompts[tree_id] = prompt
        if record["parent"] is not None:
            parent = by_uid[record["parent"]]
            assert parent["tree_id"] == tree_id
            assert parent["t"] <= record["t"]
            shared = replay_history_prefix(record, parent)
            assert 0 < shared <= len(prompt)
            assert shared % prompt.block_size == 0
            if tree_id not in shared_sessions:
                assert torch.equal(prompt.tensor()[:shared],
                                   parent["prompt_token_ids"].tensor()[:shared])
                shared_sessions.add(tree_id)
        by_uid[record["uid"]] = record

    assert len(first_prompts) == 4
    assert shared_sessions == first_prompts.keys()
    for prompt in first_prompts.values():
        tensor = prompt.tensor()
        assert tensor.dtype == torch.int32
        assert tensor.numel() == len(prompt)


def test_nested_sessions_longest_prefix_and_early_close(tmp_path, monkeypatch):
    def request(start, step, blocks, **fields):
        return dict(start_ms=start, step=step, block_ids=blocks, **fields)

    first = request(1000, 0, [1, 2, 3])
    branch = request(1100, 1, [1, 20])
    deepest = request(1100, 2, [1, 2, 3, 4])
    nested = dict(harness="kilo", requests=[deepest])
    subagent = dict(harness="codex", requests=[branch, request(
        1100, 0, [], tool_calls=[{"subagent": nested}],
    )])
    first["tool_calls"] = [{"subagent_session": subagent}]
    sessions = [
        dict(session_id="single", start_ms=1000, requests=[request(1000, 0, [1])]),
        dict(session_id="oversized", start_ms=1000, requests=[
            request(1000, 0, [1]), request(1100, 1, [1, 2, 3, 4, 5]),
        ]),
        dict(session_id="eligible", harness="hermes", start_ms=1000, requests=[
            request(1200, 1, [1, 2, 3, 4]), first,
        ]),
        dict(session_id="other", harness="pi", start_ms=1000, requests=[
            request(1000, 0, [1, 2, 3, 4]), request(1100, 1, [1]),
        ]),
    ]
    trace = tmp_path / "alternate.jsonl.zst"
    trace.touch()
    stream = io.StringIO("\n".join(map(json.dumps, sessions)) + "\ninvalid JSON\n")

    @contextmanager
    def open_stream(path):
        assert path == trace
        with stream:
            yield stream

    monkeypatch.setattr(parser, "_open_zstd_text", open_stream)
    records = load_replay_history(tmp_path, session_limit=2, max_context=65).requests
    assert stream.closed
    assert [record["harness"] for record in records] == [
        "hermes", "codex", "kilo", "hermes", "pi", "pi",
    ]
    assert [record["t"] for record in records] == [0.0, 0.1, 0.1, 0.2, 0.0, 0.1]
    assert [record["parent"] for record in records] == [
        None, "eligible:0", "eligible:0", "eligible:2", None, "other:0",
    ]
    assert replay_history_prefix(records[2], records[0]) == 48
    assert replay_history_prefix(records[3], records[2]) == 64


def test_block_prompt_width_compatibility():
    legacy = BlockPrompt((128,), width=64)
    assert legacy.block_size == 64
    assert legacy.tensor().tolist() == list(range(128, 192))
    with pytest.raises(ValueError, match="different block sizes"):
        replay_history_prefix(
            {"prompt_token_ids": BlockPrompt((128,), block_size=16)},
            {"prompt_token_ids": legacy, "generated_token_ids": [192]},
        )


@pytest.mark.parametrize("mode", ["marconi", "default", "online"])
def test_replay_manager_uses_configured_fp32_state(mode):
    case = dict(
        gpu_count=2, tp_size=2, state_cache_dtype="float32",
        cache_bytes_per_rank=512 * 1024**2, max_running_requests=2, granularity=16,
        model=dict(name="Qwen3.5-4B", attention_layers=2, linear_layers=6,
                   kv_heads=2, head_dim=128, linear_key_heads=2, linear_value_heads=4,
                   linear_key_dim=128, linear_value_dim=128, conv_width=4),
    )
    manager = make_manager(case, mode, 512, window=8192, half_life=128)
    pool = manager.pool if mode == "marconi" else manager.logstate_pool
    assert pool.state_dtype == torch.float32
