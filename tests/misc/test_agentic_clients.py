import asyncio
import json
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from datasets.parser import BlockPrompt, load_replay_history
from experiment.agentic_cctraces import client as cctraces_client
from experiment.agentic_freeinference import client as freeinference_client
from experiment.utils import agentic_client
from experiment.utils.agentic_client import BlockTokenMapper, run_point
from experiment.utils.agentic_sampler import sample_agentic_sessions
from experiment.utils.serving_client import TokenStream


def _cc_request(t, hashes, out):
    return {
        "type": "request", "t": t, "api_time": 0.5,
        "in": 64 * len(hashes), "out": out, "hash_ids": hashes,
    }


def _cc_session(session_id, requests):
    return {"id": session_id, "block_size": 64, "hash_id_scope": "local", "requests": requests}


def _free_request(step, blocks, out):
    return {
        "step": step, "start_ms": 1000 + step * 500, "block_ids": blocks,
        "provider_tokens": {"completion": out},
    }


def _write_jsonl(path, sessions):
    data = "".join(json.dumps(session) + "\n" for session in sessions).encode()
    if path.suffix == ".zst":
        try:
            import zstandard
        except ImportError:
            zstd = shutil.which("zstd")
            if zstd is None:
                pytest.skip("The FreeInference trace requires zstandard or zstd")
            data = subprocess.run(
                [zstd, "-q", "-c"], input=data, capture_output=True, check=True,
            ).stdout
        else:
            data = zstandard.ZstdCompressor().compress(data)
    path.write_bytes(data)
    return path


@pytest.fixture
def cc_trace(tmp_path):
    return _write_jsonl(tmp_path / "traces.jsonl", [
        _cc_session("cc", [
            _cc_request(1, [1, 2], 20),
            _cc_request(2, [1, 2, 3], 3),
            _cc_request(3, [1, 4], 2),
        ]),
    ])


@pytest.fixture
def free_trace(tmp_path):
    # Each branch touches a different deepest block last owned by the root.
    root = _free_request(0, [1, 2, 3], 6)
    root["tool_calls"] = [{"subagent_session": {"requests": [_free_request(1, [1, 4, 5], 1)]}}]
    return _write_jsonl(tmp_path / "free.jsonl.zst", [{
        "session_id": "free", "start_ms": 1000, "harness": "test",
        "requests": [
            root,
            _free_request(2, [1, 2, 6, 7], 2),
            _free_request(3, [1, 2, 3, 8, 9], 3),
        ],
    }])


def _recording_stream(monkeypatch, *, expected_api=None, delay=None):
    calls = {}

    async def stream(client, base, model, prompt, output_len, uid, api, *, ignore_eos, cache_session_id):
        assert ignore_eos is True
        assert cache_session_id == uid.split(":")[0]
        if expected_api is not None:
            assert api == expected_api
        start = time.perf_counter()
        cached = max((
            next((i for i, (a, b) in enumerate(zip(prompt, prior)) if a != b), min(len(prompt), len(prior)))
            for other_uid, (_, _, prior) in calls.items()
            if other_uid.split(":")[0] == cache_session_id
        ), default=0)
        generated = [900 + len(calls)] * output_len
        calls[uid] = (prompt, generated, prompt + generated)
        if delay is not None:
            await delay(uid)
        token_times = [time.perf_counter()] * output_len
        return TokenStream([start, *token_times, time.perf_counter(), time.perf_counter()], generated, cached)

    monkeypatch.setattr(agentic_client, "stream_token_ids", stream)
    return calls


@pytest.mark.parametrize("vocab_size", [131072, 248320])
def test_vocab_safe_deterministic_distinct_blocks(vocab_size):
    prompt = BlockPrompt([248047, 248063, 248047], 16)
    special = {3, 4, 100, 248046}
    kwargs = dict(safe_min_id=2, safe_margin=11, special_ids=special, seed=23)
    first = BlockTokenMapper(vocab_size, **kwargs)
    second = BlockTokenMapper(vocab_size, **kwargs)
    for mapper in (first, second):
        mapper.register_prompt("a", prompt)
        mapper.register_prompt("b", prompt)
    tokens = first.suffix("a", prompt, 0)
    assert tokens == second.suffix("a", prompt, 0)
    assert first.suffix("a", prompt, 17) == tokens[17:]
    assert all(2 <= token < vocab_size - 11 and token not in special for token in tokens)
    assert tokens[:16] == tokens[32:]
    other_tree = first.suffix("b", prompt, 0)
    assert len({tuple(tokens[:16]), tuple(tokens[16:32]), tuple(other_tree[:16])}) == 3


def test_block_mapping_resolves_collisions_and_reports_exhaustion():
    mapper = BlockTokenMapper(2)
    prompt = BlockPrompt([10, 20, 30, 40], 2)
    mapper.register_prompt("tree", prompt)
    tokens = mapper.suffix("tree", prompt, 0)
    assert len({tuple(tokens[start:start + 2]) for start in range(0, 8, 2)}) == 4
    with pytest.raises(ValueError, match="Too few safe token IDs"):
        mapper.register_prompt("tree", BlockPrompt([50], 2))


@pytest.mark.parametrize("api", ("logssms", "vllm", "sglang", "flashstates"))
def test_cc_continuation_uses_actual_output_and_interior_branch(api, cc_trace, monkeypatch):
    requests = load_replay_history(cc_trace, session_limit=1, max_context=512).requests
    calls = _recording_stream(monkeypatch, expected_api=api)
    mapper = BlockTokenMapper(1000)
    stats, history = asyncio.run(run_point(
        "mock", "mock", requests, api=api, mapper=mapper, concurrency=1, output_cap=7,
    ))
    root, continuation, branch = history
    root_prompt, root_generated, root_full = calls[root["uid"]]
    cont_prompt = calls[continuation["uid"]][0]
    branch_prompt = calls[branch["uid"]][0]
    assert len(root_generated) == root["output_len"] == 7
    assert continuation["trace_shared_len"] == len(root_prompt) + 20
    assert cont_prompt == root_full + mapper.suffix("cc", requests[1]["prompt_token_ids"], len(root_full))
    assert continuation["expected_reusable_len"] == continuation["cached_tokens"] == len(root_full)
    assert branch["parent"] == continuation["uid"]
    assert branch_prompt == cont_prompt[:64] + mapper.suffix("cc", requests[2]["prompt_token_ids"], 64)
    assert branch["expected_reusable_len"] == branch["cached_tokens"] == 64
    assert all(entry["prefix_exact"] for entry in history)
    assert [entry["output_len"] for entry in history] == [7, 3, 2]
    assert stats["requested_out"] == stats["out_tokens"] == 12
    assert stats["cache"]["continuations_with_hits"] == stats["exact_continuations"] == 2
    assert stats["cache"]["cached_generated_prefix_tokens"] == 7
    assert stats["cache"]["admitted_hit_fraction"] == 1


@pytest.mark.parametrize("limit", [None, 1, 2])
def test_freeinference_causal_fanout_and_live_generated_prefix(free_trace, monkeypatch, limit):
    requests = load_replay_history(free_trace, session_limit=1, max_context=512).requests
    root, first, second, linear = requests
    assert all(record["parent"] == root["uid"] for record in (first, second, linear))
    # The parser assigns a block to its latest request. Add a true second
    # full-prefix sibling to exercise shared generated IDs on both branches.
    extra = dict(linear, uid="free:4", dispatch_index=4)
    extra["prompt_token_ids"] = BlockPrompt(
        [*root["prompt_token_ids"].blocks, 1234567, 1234568], 16,
    )

    async def replay():
        root_done = asyncio.Event()

        async def delay(uid):
            if uid == root["uid"]:
                await asyncio.sleep(0)
                root_done.set()
            else:
                assert root_done.is_set()
                await asyncio.sleep(0)

        calls = _recording_stream(monkeypatch, delay=delay)
        stats, history = await run_point(
            "mock", "mock", [*requests, extra], api="logssms", mapper=BlockTokenMapper(1000),
            concurrency=1, max_in_flight_per_session=limit, freeinference=True, save_token_ids=True,
        )
        return calls, stats, history

    calls, stats, history = asyncio.run(replay())
    assert [entry["expected_reusable_len"] for entry in history] == [0, 16, 32, 54, 54]
    assert [entry["trace_shared_len"] for entry in history] == [0, 16, 32, 48, 48]
    assert stats["peak_inflight_per_session"] == (limit or 4)
    assert stats["exact_continuations"] == 4
    assert stats["cache"]["cached_generated_prefix_tokens"] == 12
    for entry in history[1:]:
        sent = entry["prompt_token_ids"]
        reusable = entry["expected_reusable_len"]
        assert sent == calls[entry["uid"]][0]
        assert sent[:reusable] == calls[root["uid"]][2][:reusable]
        assert entry["actual_parent_prefix_len"] >= reusable
        assert history[0]["tics"][-1] == entry["parent_completed_at"] <= entry["dispatched_at"]
    assert history[-1]["prompt_token_ids"][54:] != history[-2]["prompt_token_ids"][54:]


def test_agentic_sampler_prefers_deep_revisits_with_concurrent_branches(tmp_path):
    trace = _write_jsonl(tmp_path / "sampling.jsonl", [
        _cc_session("append", [
            _cc_request(0, [1, 2], 16),
            _cc_request(1, [1, 2, 3], 16),
        ]),
        _cc_session("branch", [
            _cc_request(0, [1, 2, 3, 4], 16),
            _cc_request(1, [1, 5], 16),
            _cc_request(1.25, [1, 6], 16),
        ]),
        _cc_session("too_long", [_cc_request(0, list(range(9)), 16)]),
    ])
    sample = sample_agentic_sessions(trace, count=1, max_context=512)
    assert sample["eligible_sessions"] == 2
    assert sample["session_ids"] == ["branch"]
    session, = sample["sessions"]
    assert session["deep_revisit_score"] == pytest.approx(2 * (1 - 64 / 272) / 3)
    assert session["concurrent_branch_score"] == pytest.approx(2 / 3)
    assert session["unique_prompt_tokens"] == 6 * 64
    replay = load_replay_history(trace, max_context=512, session_ids=sample["session_ids"])
    assert [row["uid"] for row in replay.requests] == ["branch:0", "branch:1", "branch:2"]
    assert [row["dispatch_index"] for row in replay.requests] == [0, 1, 2]


def test_sliding_session_window_replaces_finished_session_immediately(tmp_path, monkeypatch):
    trace = _write_jsonl(tmp_path / "window.jsonl", [
        _cc_session(session_id, [_cc_request(0, [1], 1), _cc_request(2, [1, 2], 2)])
        for session_id in ("slow", "fast", "next", "last")
    ])
    requests = load_replay_history(trace, session_limit=4, max_context=512).requests

    async def replay():
        released = asyncio.Event()
        active = set()
        seen = set()
        peak = 0

        async def delay(uid):
            nonlocal peak
            session, index = uid.split(":")
            if index == "0":
                seen.add(session)
                active.add(session)
                peak = max(peak, len(active))
            if uid == "slow:0":
                await released.wait()
            if uid == "last:0":
                assert active == {"slow", "last"}
                released.set()
            if index == "1":
                active.remove(session)

        _recording_stream(monkeypatch, delay=delay)
        stats, history = await run_point(
            "mock", "mock", requests, api="sglang", mapper=BlockTokenMapper(1000),
            concurrency=2, request_timeout=2,
        )
        assert not active
        assert seen == {"slow", "fast", "next", "last"}
        assert peak == stats["peak_active_sessions"] == stats["concurrency"] == 2
        assert stats["sessions"] == 4
        assert len(history) == 8
        assert [entry["uid"] for entry in sorted(history, key=lambda entry: entry["live_dispatch_index"])][:3] == [
            "slow:0", "fast:0", "fast:1",
        ]

    asyncio.run(replay())


@pytest.mark.parametrize("client,dataset,trace_fixture,save_ids", [
    (cctraces_client, "cc-traces-weka-062126", "cc_trace", False),
    (freeinference_client, "freeinference", "free_trace", True),
])
def test_cli_defaults_and_output_schema(client, dataset, trace_fixture, save_ids, tmp_path, monkeypatch, request):
    defaults = client.parse_args(["--prepare-only", "--vocab-size", "1000"])
    assert defaults.dataset == dataset
    assert (defaults.concurrency, defaults.num_sessions, defaults.max_seq_len, defaults.output_cap) == (8, 16, 262144, 1024)
    assert client.parse_args([
        "--prepare-only", "--vocab-size", "1000", "--concurrency", "16", "--serial-per-session",
    ]).num_sessions == 32
    assert client.parse_args([
        "--prepare-only", "--vocab-size", "1000", "--serial-per-session",
    ]).max_in_flight_per_session == 1
    trace = request.getfixturevalue(trace_fixture)
    _recording_stream(monkeypatch)
    args = [
        "--dataset", str(trace), "--api", "logssms", "--base-url", "http://mock",
        "--vocab-size", "1000", "--num-sessions", "1", "--out-dir", str(tmp_path),
        "--name", "run", "--engine", "LogState", "--output-cap", "4",
    ]
    if save_ids:
        args.append("--save-token-ids")
    assert client.main(args) == 0
    run_dir = tmp_path / "run"
    manifest, report, history = (
        json.loads((run_dir / f"{name}.json").read_text())
        for name in ("manifest", "report", "history")
    )
    assert manifest["token_synthesis"]["vocab_size"] == 1000
    assert manifest["freeinference_full_prompt_continuation"] == save_ids
    assert manifest["num_sessions"] == 1
    assert report["status"] == "complete"
    assert report["engine"] == "LogState"
    stats = report["stats"]
    assert stats["n"] == len(history["requests"]) == len(manifest["requests"])
    assert stats["sessions"] == 1
    assert stats["chunks_ok"]
    assert stats["cache"]["overall_hit_fraction"] > 0
    assert len(stats["input_trace_sha256"]) == len(stats["output_trace_sha256"]) == 64
    assert stats["requested_out"] == sum(entry["output_len"] for entry in history["requests"])
    for entry in history["requests"]:
        assert ({"prompt_token_ids", "generated_token_ids"} <= entry.keys()) == save_ids
        assert entry["tics"] and entry["prompt_len"] and entry["prompt_sha256"]


def test_cli_loads_model_tokenizer_and_excludes_special_ids(cc_trace, monkeypatch, tmp_path):
    loaded = []

    def from_pretrained(model):
        loaded.append(model)
        return SimpleNamespace(vocab_size=1000, all_special_ids=[0, 2, 5, 10])

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=from_pretrained),
    ))
    calls = _recording_stream(monkeypatch)
    assert cctraces_client.main([
        "--dataset", str(cc_trace), "--api", "logssms", "--base-url", "http://mock",
        "--model", "mock-model", "--num-sessions", "1", "--out-dir", str(tmp_path),
        "--name", "tokenizer", "--safe-min-id", "2", "--safe-margin", "6",
        "--special-token-ids", "9",
    ]) == 0
    assert loaded == ["mock-model"]
    root_prompt = calls["cc:0"][0]
    assert all(2 <= token < 994 and token not in {2, 5, 9, 10} for token in root_prompt)
