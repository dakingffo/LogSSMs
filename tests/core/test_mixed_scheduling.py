from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from logssms.core import Batch, ChunkedRequest, Request, SamplingParams
from logssms.distributed import DistributedInfo
from logssms.engine import ForwardInput, ForwardOutput
from logssms.engine.config import EngineConfig
from logssms.scheduler.config import SchedulerConfig
from logssms.scheduler.decode import DecodeManager
from logssms.scheduler.prefill import PendingRequest, PrefillAdder, PrefillManager
from logssms.scheduler.scheduler import Scheduler
from logssms.server.args import parse_args
from logssms.utils.mixed import prefill_buckets, select_prefill_partition
from tests.core.test_prefill_overlap import make_cache_stub


def request(uid, *, chunked=False):
    return (ChunkedRequest if chunked else Request)(
        input_ids=torch.tensor([1, 2], dtype=torch.int32),
        table_idx=uid, cached_len=1, output_len=20, uid=uid,
        sampling_params=SamplingParams(ignore_eos=True, max_tokens=20),
        cache_handle=None, max_device_len=22,
    )


def manager(count=0, budget=16):
    cache = make_cache_stub(
        lazy_free_region=nullcontext,
        cache_req=lambda *_args, **_kwargs: None,
        _reservation_size=lambda n, **_kwargs: n,
    )
    result = DecodeManager(
        SimpleNamespace(page_size=1, decode_batch_budget=budget),
        torch.device("cpu"), cache,
        SimpleNamespace(token_pool=torch.zeros((32, 64), dtype=torch.int32)), 0,
    )
    result.running_reqs = {i: request(i) for i in range(1, count + 1)}
    return result


def scheduler(monkeypatch, count=3, max_running=8, budget=16, policy="mixed", admitted=True):
    s = object.__new__(Scheduler)
    s.config = SimpleNamespace(
        scheduling_policy=policy, mixed_prefill_tokens=128, max_running_req=max_running,
    )
    s.ar_manager = manager(count, budget)
    s.cache_manager = s.ar_manager.cache_manager
    s.prefill_manager = PrefillManager(s.ar_manager.token_pool)
    s.prefill_manager.pending_list = [
        PendingRequest(i, torch.arange(8), SamplingParams(max_tokens=20))
        for i in (24, 25, 26)
    ]
    s.prefill_budget = 1024
    s.table_manager = SimpleNamespace()
    s.profiler = SimpleNamespace(
        enabled=False, record_schedule=nullcontext,
        record_schedule_step=lambda *_args: nullcontext(),
        record_prepare=lambda *_args, **_kwargs: nullcontext(),
        record_ar_no_batch=lambda: None,
    )
    s.engine = SimpleNamespace(
        prepare_batch=lambda batch, _cache: batch,
        decode_graph_runner=SimpleNamespace(can_use_cuda_graph=lambda _batch: False),
        piecewise_graph_runner=SimpleNamespace(can_use_cuda_graph=lambda _batch: False),
        mixed_graph_runner=SimpleNamespace(can_use_cuda_graph=lambda _batch: False,
            admission_buckets=tuple(p for p in prefill_buckets(128, 32) if len(p) < max_running)),
    )
    runner = s.engine.mixed_graph_runner
    runner.partition = lambda lengths: select_prefill_partition(runner.admission_buckets, lengths)
    s._report_stall = lambda _adder: None
    attempts = []

    def add(adder, pending):
        adder._select_budget(pending.input_len)
        attempts.append((pending.uid, adder.token_budget, adder.admission))
        return request(pending.uid) if admitted else None

    monkeypatch.setattr("logssms.scheduler.prefill.PrefillAdder.try_add_one", add)
    return s, attempts


@pytest.mark.parametrize("count,limit,budget,size", [
    (1, 8, 16, 4), (2, 8, 16, 5), (3, 8, 16, 6),
    (8, 6, 16, 6), (15, 16, 16, 16), (8, 8, 2, 5),
    (20, 32, 32, 23), (20, 24, 32, 23),
])
def test_mixed_request_capacity_and_only_selected_prefill_analyzed(monkeypatch, count, limit, budget, size):
    s, attempts = scheduler(monkeypatch, count, limit, budget)
    s.ar_manager.inflight_uids[1] = {99}
    batch = s._schedule_next_batch()
    assert batch.phase == "mixed"
    assert batch.size == size
    selected = 3
    assert [req.uid for req in batch.prefill_reqs] == [24, 25, 26][:selected]
    assert [p.uid for p in s.prefill_manager.pending_list] == [24, 25, 26][selected:]
    assert len(attempts) == selected and attempts[0][1] == 128
    assert s.ar_manager.inflight_uids[0] == {99}  # Exactly one window rotation.
    assert s.ar_manager.inflight_uids[1] == {r.uid for r in batch.decode_reqs}


@pytest.mark.parametrize("policy,count", [("mixed", 0), ("prefill-first", 3)])
def test_no_decode_or_legacy_policy_uses_full_prefill_budget(monkeypatch, policy, count):
    s, attempts = scheduler(monkeypatch, count=count, policy=policy)
    batch = s._schedule_next_batch()
    assert batch.phase == "prefill" and batch.size == 3
    assert all(attempt[1] == 1024 for attempt in attempts)


def test_unavailable_prefill_falls_back_to_decode(monkeypatch):
    s, attempts = scheduler(monkeypatch, admitted=False)
    batch = s._schedule_next_batch()
    assert batch.phase == "decode" and batch.size == 3
    assert len(attempts) == 1
    assert len(s.prefill_manager.pending_list) == 3


def test_mixed_admission_respects_partition_capacities(monkeypatch):
    s, _ = scheduler(monkeypatch, count=2)
    s.prefill_manager.pending_list.append(
        PendingRequest(27, torch.arange(8), SamplingParams(max_tokens=20))
    )
    lengths = {24: 36, 25: 52, 26: 40, 27: 8}
    seen = []
    def add(adder, pending):
        adder._select_budget(lengths[pending.uid])
        seen.append((pending.uid, adder.token_budget))
        length = lengths[pending.uid]
        if length > adder._chunk_budget(length):
            return None
        adder._mixed_lengths.append(length)
        adder.token_budget -= length
        return Request(torch.zeros(length, dtype=torch.int32), pending.uid, 0, 20,
                       pending.uid, pending.sampling_params, None, length + 20)
    monkeypatch.setattr("logssms.scheduler.prefill.PrefillAdder.try_add_one", add)
    batch = s._schedule_next_batch()
    assert batch.prefill_count == 2 and batch.prefill_tokens == 88
    assert len(batch.decode_reqs) == 2 and batch.size == 4
    assert seen == [(24, 128), (25, 92), (26, 40)]
    assert [p.uid for p in s.prefill_manager.pending_list] == [26, 27]


@pytest.mark.parametrize("lengths", [(16, 64, 16), (32, 16, 64)])
def test_mixed_admits_fcfs_then_sorts_prefill_rows(monkeypatch, lengths):
    s, _ = scheduler(monkeypatch, count=2)
    arrivals = dict(zip((24, 25, 26), lengths, strict=True))
    seen = []

    def add(adder, pending):
        length = arrivals[pending.uid]
        assert adder._remaining_prefill_budget(length) >= length
        seen.append(pending.uid)
        adder._mixed_lengths.append(length)
        adder.token_budget -= length
        cls = ChunkedRequest if pending.uid == 25 else Request
        return cls(torch.zeros(length, dtype=torch.int32), pending.uid, 0, 20,
                   pending.uid, pending.sampling_params, None, length + 20)

    monkeypatch.setattr(PrefillAdder, "try_add_one", add)
    batch = s._schedule_next_batch()
    assert seen == [24, 25, 26]
    assert [req.extend_len for req in batch.prefill_reqs] == sorted(lengths, reverse=True)
    assert batch.prefill_partition == (64, 32, 32)
    assert [req.uid for req in batch.decode_reqs] == [1, 2]
    assert [pending.uid for pending in s.prefill_manager.pending_list] == [25]
    assert s.prefill_manager.pending_list[0].chunked_req in batch.prefill_reqs


@pytest.mark.parametrize("head_len,tail_len,cached_len,chunked,phase,lengths,pending", [
    (100, 30, 0, False, "mixed", [100], [25]),
    (100, 8000, 0, False, "mixed", [100], [25]),
    (128, 30, 0, False, "mixed", [128], [25]),
    (129, 30, 0, False, "prefill", [129, 30], []),
    (8000, 30, 0, False, "prefill", [8000, 30], []),
    (9000, 30, 0, False, "prefill", [8192], [24, 25]),
    (8000, 30, 7900, False, "mixed", [100], [25]),
    (8000, 30, 7800, False, "prefill", [200, 30], []),
    (8000, 30, 7900, True, "mixed", [100], [25]),
    (8000, 30, 7800, True, "prefill", [200, 30], []),
])
def test_head_remaining_tokens_choose_prefill_or_mixed(
    monkeypatch, head_len, tail_len, cached_len, chunked, phase, lengths, pending,
):
    try_add_one = PrefillAdder.try_add_one
    decode_count = 3
    s, _ = scheduler(monkeypatch, count=decode_count)
    monkeypatch.setattr(PrefillAdder, "try_add_one", try_add_one)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)
    s.prefill_budget = 8192
    s.prefill_manager.pending_list = [
        PendingRequest(24, torch.arange(head_len, dtype=torch.int32), SamplingParams(max_tokens=20)),
        PendingRequest(25, torch.arange(tail_len, dtype=torch.int32), SamplingParams(max_tokens=20)),
    ]
    if chunked:
        head = s.prefill_manager.pending_list[0]
        head.chunked_req = ChunkedRequest(
            head.input_ids[:cached_len], 24, cached_len - 64, 20, 24,
            head.sampling_params, None, head_len + 20,
        )
        head.chunked_req.cached_len = cached_len
    matched = []
    def match(req):
        matched.append(req.uid)
        return SimpleNamespace(cuda_handle=SimpleNamespace(
            cached_len=cached_len if req.uid == 24 else 0,
        ))
    cache = s.cache_manager
    cache.match_req = match
    cache.plan_prefill_chunk = min
    cache._try_pin_prefill = lambda *_args, **_kwargs: True
    cache.record_match = lambda *_args, **_kwargs: None
    cache.record_prefill_wait = lambda *_args: None
    cache.init_with_handle = lambda *_args: None
    indices = iter([25] if chunked else [24, 25])
    s.table_manager = SimpleNamespace(
        available_size=2,
        allocate=lambda: next(indices),
        token_pool=torch.zeros((32, 10000), dtype=torch.int32),
    )

    batch = s._schedule_next_batch()
    assert batch.phase == phase
    assert [r.extend_len for r in batch.prefill_reqs] == lengths
    assert batch.prefill_tokens == sum(lengths)
    assert [req.uid for req in s.prefill_manager.pending_list] == pending
    assert len(batch.decode_reqs) == (decode_count if phase == "mixed" else 0)
    assert matched == ([24] if len(lengths) == 1 else [24, 25])[int(chunked):]
    assert set(s.ar_manager.running_reqs) == set(range(1, decode_count + 1))


@pytest.mark.parametrize("eligible", [False, True])
def test_mixed_prepare_profile_uses_runner_graph_eligibility(monkeypatch, eligible):
    s, _ = scheduler(monkeypatch)
    checked, recorded = [], []
    def can_use(batch):
        checked.append(batch)
        return eligible
    s.engine.mixed_graph_runner.can_use_cuda_graph = can_use
    def record(batch, *, graph_used):
        recorded.append((batch, graph_used))
        return nullcontext()
    s.profiler.record_prepare = record
    batch = s._schedule_next_batch()
    assert batch.is_mixed
    assert checked == [batch]
    assert recorded == [(batch, eligible)]


@pytest.mark.parametrize("policy", ["prefill-first", "mixed"])
@pytest.mark.parametrize("pending", [False, True])
def test_reservation_scans_only_when_prefill_pending(monkeypatch, policy, pending):
    s, attempts = scheduler(monkeypatch, policy=policy)
    if not pending:
        s.prefill_manager.pending_list.clear()
    previous = request(23, chunked=True)
    s.prefill_manager.inflight_reqs[23] = previous
    calls = []
    def reserve(tokens, *, table_idx):
        calls.append((table_idx, tokens))
        return tokens
    s.cache_manager._reservation_size = reserve
    batch = s._schedule_next_batch()
    if pending:
        assert calls == [(1, 20), (2, 20), (3, 20), (23, 20)]
        assert attempts[0][2].reserved == 80
        assert attempts[0][2].inflight_prefill == (previous,)
        assert batch.phase == ("mixed" if policy == "mixed" else "prefill")
    else:
        assert calls == [] and attempts == []
        assert batch.phase == "decode"


def test_mixed_policy_decode_fallback_rotates(monkeypatch):
    s, _ = scheduler(monkeypatch, count=5, budget=1, admitted=False)
    seen = []
    for _ in range(5):
        seen.append(s._schedule_next_batch().reqs[0].uid)
        s.ar_manager.on_prefill_scheduled()
    assert seen == [1, 2, 3, 4, 5]


def test_mixed_chunk_continuation_keeps_pending_order_and_abort_frontier():
    p = PrefillManager(torch.zeros((32, 64), dtype=torch.int32))
    p.pending_list = [
        PendingRequest(i, torch.arange(12), SamplingParams(max_tokens=20))
        for i in (0, 1)
    ]
    calls = []

    def add(pending):
        calls.append(pending.uid)
        cached = pending.chunked_req.cached_len if pending.chunked_req else 0
        return ChunkedRequest(
            pending.input_ids[:cached + 2], pending.uid, cached, 20, pending.uid,
            pending.sampling_params, None, 32,
        )

    first = p.schedule_next_batch(SimpleNamespace(try_add_one=add), max_requests=1)
    batch = Batch(first.reqs + [request(2)], "mixed", num_prefill_reqs=1)
    mapping = (torch.tensor([2]), torch.tensor([2]))
    p.advance_for_next_schedule(
        None, (batch, None, None, mapping),
        SimpleNamespace(next_tokens_gpu=torch.tensor([-1, 9], dtype=torch.int32)),
    )
    second = p.schedule_next_batch(SimpleNamespace(try_add_one=add), max_requests=1)
    assert calls == [0, 0]
    assert [req.uid for req in p.pending_list] == [0, 1]
    assert second.reqs[0].cached_len == 2
    assert second.reqs[0].device_len == 4
    aborted, inflight = p.abort_req(0)
    assert aborted is second.reqs[0] and inflight and aborted.aborted
    assert [req.uid for req in p.pending_list] == [1]


def test_bounded_decode_selection_rotates_even_after_inflight_window_clears():
    m = manager(5)
    seen = []
    for _ in range(10):
        batch = m.schedule_next_batch(max_requests=1)
        seen.append(batch.reqs[0].uid)
        m.on_prefill_scheduled()
    assert seen == [1, 2, 3, 4, 5] * 2
    m.running_reqs[2].aborted = True
    assert m.candidate_count == 4
    assert all(r.uid != 2 for r in m.schedule_next_batch(max_requests=5).reqs)


def test_unbounded_decode_retains_inflight_priority_and_insertion_order():
    m = manager(5, budget=3)
    m.inflight_uids[1] = {1, 3}
    original_order = list(m.running_reqs)
    assert [r.uid for r in m.schedule_next_batch().reqs] == [2, 4, 5]
    assert list(m.running_reqs) == original_order


@pytest.mark.parametrize("chunked", [False, True])
def test_mixed_advance_and_process_use_per_request_phase(chunked):
    m = manager(1)
    prefill, decode = request(0, chunked=chunked), m.running_reqs[1]
    batch = Batch([prefill, decode], "mixed", num_prefill_reqs=1)
    rows = [1] if chunked else [0, 1]
    mapping = (torch.tensor(rows), torch.tensor([2] * len(rows)))
    inp = ForwardInput(batch, None, (torch.empty(0), torch.empty(0)), mapping)
    tokens = torch.tensor([-1 if chunked else 7, 8], dtype=torch.int32)
    out = ForwardOutput(tokens, tokens, None)
    p = PrefillManager(m.token_pool)
    p.advance_for_next_schedule(None, inp, out)
    assert prefill.cached_len == 2 and decode.cached_len == 1
    assert m.token_pool[0, 2].item() == (0 if chunked else 7)
    assert m.token_pool[1, 2].item() == 8
    m.advance_for_overlap(batch)
    assert prefill.device_len == 2 and decode.device_len == 3
    reply, finished = m.process(None, inp, out)
    assert not finished
    assert [r.uid for r in reply] == rows
    assert prefill.device_len == (2 if chunked else 3)
    assert decode.device_len == 3
    assert (0 in m.running_reqs) == (not chunked)
    if not chunked:
        assert reply[0].cached_tokens == 1
    assert reply[-1].cached_tokens is None


def test_finished_decode_in_overlapping_mixed_batch_is_aborted():
    m = manager(1)
    req = m.running_reqs[1]
    req.sampling_params.ignore_eos = False
    previous = Batch([req], "decode")
    m.advance_for_overlap(previous)
    ongoing = Batch([request(0), req], "mixed", num_prefill_reqs=1)
    m.inflight_uids[1] = {1}
    m.advance_for_overlap(ongoing)
    inp = ForwardInput(previous, None, None, None)
    out = ForwardOutput(torch.tensor([0]), torch.tensor([0]), None)
    reply, finished = m.process(None, inp, out)
    assert reply[0].finished and finished == {req}
    assert req.aborted and 1 not in m.running_reqs
    out = ForwardOutput(torch.tensor([5, 6]), torch.tensor([5, 6]), None)
    reply, _ = m.process(None, ForwardInput(ongoing, None, None, None), out)
    assert [r.uid for r in reply] == [0]


def config_kwargs():
    return dict(model_path="unused", tp_info=DistributedInfo(0, 1), dtype=torch.float32)


@pytest.mark.parametrize("granularity", [16, 32, 64])
def test_logstate_mixed_budget_alignment(tmp_path, granularity):
    from logssms.cache.config import LogStateCacheConfig

    for budget in (granularity, 3 * granularity):
        config = EngineConfig(
            **config_kwargs(), cache_type="logstate",
            cache_config=LogStateCacheConfig(granularity=granularity),
            scheduling_policy="mixed", mixed_prefill_tokens=budget,
        )
        assert config.mixed_prefill_tokens == budget
        args = parse_args([
            "--model", str(tmp_path), "--dummy-weight", "--dtype", "float32",
            "--cache-type", "logstate", "--granularity", str(granularity),
            "--scheduling-policy", "mixed", "--mixed-prefill-tokens", str(budget),
        ])
        assert args.mixed_prefill_tokens == budget
    with pytest.raises(ValueError, match="positive multiple"):
        EngineConfig(**config_kwargs(), cache_config=LogStateCacheConfig(granularity=granularity),
                     mixed_prefill_tokens=granularity + 1)
    with pytest.raises(SystemExit):
        parse_args(["--model", "unused", "--cache-type", "logstate",
                    "--granularity", str(granularity), "--mixed-prefill-tokens", str(granularity + 1)])


@pytest.mark.parametrize("kwargs", [
    {"mixed_prefill_tokens": 0}, {"mixed_prefill_tokens": -64},
    {"mixed_prefill_tokens": 65}, {"scheduling_policy": "other"},
    {"scheduling_policy": "mixed", "speculative_algorithm": "mtp"},
])
def test_engine_config_rejects_invalid_mixed_settings(kwargs):
    with pytest.raises(ValueError):
        EngineConfig(**config_kwargs(), **kwargs)


def test_explicit_mixed_budget_fits_64_token_prefill(tmp_path):
    config = SchedulerConfig(
        **config_kwargs(), scheduling_policy="mixed", mixed_prefill_tokens=64, max_prefill_tokens=64,
    )
    assert config.mixed_prefill_tokens == 64
    args = parse_args([
        "--model", str(tmp_path), "--dummy-weight", "--dtype", "float32",
        "--scheduling-policy", "mixed", "--max-prefill-tokens", "64", "--mixed-prefill-tokens", "64",
    ])
    assert args.mixed_prefill_tokens == args.max_prefill_tokens == 64


@pytest.mark.parametrize("mode", ("hybrid", "partition", "piecewise"))
def test_prefill_graph_mode_cli_and_engine_config(tmp_path, mode):
    argv = ["--model", str(tmp_path), "--dummy-weight", "--dtype", "float32"]
    assert parse_args(argv).prefill_graph_mode == "hybrid"
    assert parse_args([*argv, "--prefill-graph-mode", mode]).prefill_graph_mode == mode
    assert EngineConfig(**config_kwargs()).prefill_graph_mode == "hybrid"
    assert EngineConfig(**config_kwargs(), prefill_graph_mode=mode).prefill_graph_mode == mode


@pytest.mark.parametrize("args", [
    ["--mixed-prefill-tokens", "0"], ["--mixed-prefill-tokens", "65"],
    ["--scheduling-policy", "mixed", "--mixed-prefill-tokens", "256", "--max-prefill-tokens", "128"],
    ["--scheduling-policy", "mixed", "--speculative-algorithm", "mtp"],
])
def test_cli_rejects_invalid_mixed_settings_before_model_resolution(args):
    with pytest.raises(SystemExit):
        parse_args(["--model", "unused", *args])


@pytest.mark.parametrize("policy", ["prefill-first", "mixed"])
def test_cli_scheduling_fields_reach_engine_config(tmp_path, policy):
    config = parse_args([
        "--model", str(tmp_path), "--dummy-weight", "--dtype", "float32",
        "--scheduling-policy", policy, "--mixed-prefill-tokens", "192",
    ])
    assert isinstance(config, EngineConfig)
    assert config.scheduling_policy == policy
    assert config.mixed_prefill_tokens == 192


@pytest.mark.parametrize("value, expected", [(None, True), ("false", False), ("true", True)])
def test_cli_logstate_hit_materialization(tmp_path, value, expected):
    argv = ["--model", str(tmp_path), "--dummy-weight", "--dtype", "float32", "--cache-type", "logstate"]
    if value is not None:
        argv.extend(("--hit-materialization", value))
    assert parse_args(argv).cache_config.enable_hit_materialization is expected
