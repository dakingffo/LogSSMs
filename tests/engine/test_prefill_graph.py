from contextlib import contextmanager, nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from logssms.cache.config import LogStateCacheConfig
from logssms.core import Batch, ChunkedRequest, Request, SamplingParams
from logssms.engine.engine import Engine
from logssms.engine.mixed_graph import MixedGraphRunner
from logssms.engine.piecewise_graph import PiecewiseGraphRunner
from logssms.engine.prefill_graph import PrefillGraphRunner
from logssms.layers.attention_backend import fi
from logssms.layers.linear_attention_backend.logstate import LogStateLinearAttnMetadata
from logssms.layers.linear_attention_backend.mixed import MixedLinearCopyPlan, prepare_prefill_linear_metadata
from logssms.layers.linear_attention_backend.standard import LinearAttnMetadata, PackedLinearIndices
from logssms.scheduler.prefill import PrefillManager


def req(row, length, *, chunked=False, cached_len=0):
    cls = ChunkedRequest if chunked else Request
    return cls(torch.arange(cached_len + length, dtype=torch.int32), row, cached_len,
               4, row, SamplingParams(temperature=(row + 1) / 10), None, cached_len + length + 4)


@pytest.mark.parametrize("logstate", [False, True])
def test_prefill_linear_normalization_and_replay(logstate):
    def metadata(lengths):
        batch = Batch([req(i, n) for i, n in enumerate(lengths)], "prefill")
        tokens = sum(lengths)
        indices = PackedLinearIndices.from_lengths(lengths, torch.device("cpu"), 16 if logstate else 64)
        slots = torch.arange(len(lengths), dtype=torch.int32)
        writes = torch.arange(len(indices.chunk_indices), dtype=torch.int32)
        conv = torch.arange(tokens, dtype=torch.int32)
        if logstate:
            batch.linear_attn_metadata = LogStateLinearAttnMetadata(
                "prefill", slots, conv, conv, slots.clone(), torch.zeros_like(slots), torch.empty(0, dtype=torch.int32),
                cu_seqlens=indices.cu_seqlens, prefill_indices=indices, chunk_write_slots=writes,
                log_write_slots=conv, conv_token_slots=conv, conv_token_granules=conv,
            )
        else:
            batch.linear_attn_metadata = LinearAttnMetadata(
                "prefill", None, prefill_indices=indices, baseline_slots=slots, chunk_write_slots=writes,
                checkpoint_slots=writes, checkpoint_chunks=writes, snapshot_rows=writes,
                snapshot_reqs=writes, conv_token_slots=conv,
            )
        return batch

    from logssms.core import get_global_ctx, set_global_ctx, Context
    from tests.utils import clear_global_ctx
    clear_global_ctx()
    ctx = Context(16)
    ctx.linear_state = SimpleNamespace(layout=SimpleNamespace(granularity=16))
    set_global_ctx(ctx)
    try:
        source = metadata([19, 5])
        original = source.linear_attn_metadata
        normalized = prepare_prefill_linear_metadata(source, 128, 3)
        captured = prepare_prefill_linear_metadata(metadata([64, 32, 32]), 128, 3)
        MixedLinearCopyPlan(captured).copy(normalized)
        assert normalized is source.linear_attn_metadata and normalized is not original
        assert len(original.conv_token_slots) == 24
        assert captured.prefill_indices.cu_seqlens.tolist() == [0, 19, 24, 24]
        assert captured.conv_token_slots.tolist() == list(range(24)) + [-1] * 104
        assert captured.prefill_indices.endings[-1].item() == -1
        assert (captured.chunk_write_slots[len(original.chunk_write_slots):] == -1).all()
        if logstate:
            assert captured.work_slots.tolist() == [0, 1, -1]
            assert captured.conv_read_slots.tolist() == [0, 1, 0]
            assert (captured.log_write_slots[24:] == -1).all()
        else:
            assert captured.baseline_slots.tolist() == [0, 1, -1]
            assert (captured.checkpoint_slots[len(original.checkpoint_slots):] == -1).all()
    finally:
        assert get_global_ctx() is ctx
        clear_global_ctx()


def fake_mapping(packet, table, *, decode, dummy_row):
    assert decode
    rows, positions = [], []
    for row, cached, end in zip(packet.table_ids.tolist(), packet.cached_lens.tolist(),
                                packet.seq_lens_cpu.tolist(), strict=True):
        rows.extend([row] * (end - cached))
        positions.extend(range(cached, end))
    rows.extend([dummy_row] * packet.prefill_padding)
    positions.extend([0] * packet.prefill_padding)
    rows, positions = torch.tensor(rows), torch.tensor(positions)
    locations = table[rows, positions]
    locations[packet.num_tokens:] = -1
    return positions.int(), (rows, positions), locations


class Graph:
    def __init__(self):
        self.launches = 0

    def replay(self):
        self.launches += 1


def make_engine(monkeypatch, *, profiled=False, policy="prefill-first", graph_bs=8,
                mode="partition", spec=False, attention=True, max_prefill_tokens=2048):
    pool = (11, 42)
    handles = []
    torch_graph = Mock(side_effect=lambda graph, *, pool, stream: handles.append(pool) or nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", torch_graph)
    monkeypatch.setattr("logssms.engine.prefill_graph.make_batch_mapping", fake_mapping)
    monkeypatch.setattr("logssms.engine.prefill_graph.logger.info_rank0", lambda _: None)
    current = None

    @contextmanager
    def forward_batch(batch):
        nonlocal current
        current = batch
        yield

    def model_forward():
        return torch.arange(current.size * 5, dtype=torch.float32).view(current.size, 5)

    engine = object.__new__(Engine)
    engine.device = torch.device("cpu")
    engine.config = SimpleNamespace(
        cache_config=LogStateCacheConfig(), cache_type="logstate",
        max_running_req=8, max_prefill_tokens=max_prefill_tokens,
        prefill_graph_mode=mode, enable_specualtive_decoding=spec,
        scheduling_policy=policy, model_config=SimpleNamespace(is_hybrid=False),
    )
    engine.max_seq_len = 2048
    engine.ctx = SimpleNamespace(kv_cache=SimpleNamespace(kv_page_size=16), forward_batch=forward_batch)
    engine.dummy_req = req(8, 1)
    engine.page_table = torch.arange(9 * engine.max_seq_len, dtype=torch.int32).view(9, -1)
    engine.model = SimpleNamespace(forward=model_forward)
    engine.stream = None
    engine.decode_graph_runner = SimpleNamespace(
        max_graph_bs=graph_bs, pool=pool, pad_batch=lambda batch: setattr(batch, "padded_reqs", batch.reqs),
        can_use_cuda_graph=lambda _: False,
    )
    engine.piecewise_graph_runner = None
    engine.attn_backend = SimpleNamespace(
        prepare_metadata=Mock(), prepare_prefill_graph_metadata=Mock(), prepare_prefill_replay=Mock(),
    )
    if attention:
        engine.attn_backend.make_prefill_capture = Mock()
    engine.sampler = SimpleNamespace(prepare=Mock(), prepare_params=Mock(),
                                     sample=Mock(return_value=torch.tensor([41, 42])))
    engine.profiler = SimpleNamespace(enabled=profiled, record_batch=Mock(side_effect=lambda *a, **k: nullcontext()),
                                      record_stage=lambda _: nullcontext())
    logits = torch.empty((8, 5), dtype=torch.bfloat16)
    engine.prefill_graph_runner = PrefillGraphRunner(engine, logits) if mode == "partition" else None
    return engine, logits, handles


@pytest.mark.parametrize("profiled", [False, True])
def test_prefill_graph_capture_pool_and_chunked_request_order(monkeypatch, profiled):
    engine, logits, pools = make_engine(monkeypatch, profiled=profiled)
    runner = engine.prefill_graph_runner
    assert len(runner.graphs) == len(pools) == 152
    assert runner.logits_buf is logits and set(pools) == {engine.decode_graph_runner.pool}
    assert all(not hasattr(graph, "logits") for graph in runner.graphs.values())
    assert runner.can_use_cuda_graph(Batch([req(1, 2048)], "prefill"))
    assert runner.can_use_cuda_graph(Batch([req(1, 1024), req(2, 512)], "prefill"))

    batch = Batch([req(0, 7), req(1, 35, chunked=True), req(2, 18)], "prefill")
    allocations = []
    cache = SimpleNamespace(
        allocate=lambda reqs, **kwargs: allocations.append([r.uid for r in reqs]),
        prepare_batch=Mock(),
    )
    data = engine.prepare_batch(batch, cache)
    assert batch.prefill_partition == (64, 32, 32)
    assert allocations == [[1, 2, 0]]
    assert [r.uid for r in batch.reqs] == [1, 2, 0]
    assert batch.sample_indices.tolist() == [52, 59]
    assert batch.sample_req_indices.tolist() == [1, 2]
    assert batch.prepared_indices.prefill_padding == 68
    assert data.input_tuple[0][60:].tolist() == [engine.dummy_req.table_idx] * 68
    assert (batch.out_loc[60:] == -1).all()
    engine.sampler.prepare_params.assert_called_once_with([r.sampling_params for r in batch.reqs[1:]])
    if profiled:
        engine.profiler.record_batch.assert_called_once_with(batch, "prepare", graph_used=True)

    batch.input_ids = batch.positions.clone()
    captured = runner.graphs[batch.prefill_partition]
    out = runner.replay(batch)
    assert out.data_ptr() == logits.data_ptr() and out.shape == (2, 5)
    assert captured.graph.launches == 1
    assert captured.batch.sample_indices[:2].tolist() == [52, 59]
    engine.attn_backend.prepare_prefill_replay.assert_called_once_with(captured.batch, batch)
    tokens = engine._sample_batch(out, batch, data.sample_args)
    assert tokens.tolist() == [-1, 41, 42]

    prefill_manager = PrefillManager(torch.zeros_like(engine.page_table))
    prefill_manager.advance_for_next_schedule(
        None, data, SimpleNamespace(next_tokens_gpu=tokens),
    )
    assert prefill_manager.token_pool[data.write_tuple].tolist() == [41, 42]
    assert batch.reqs[0].cached_len == 35


@pytest.mark.parametrize("lengths,hidden", [([2, 2048], False), ([2049, 1], False), ([1025, 200], False),
                                            ([3, 120], True)])
def test_prefill_eager_fallback_does_not_reorder_or_set_graph_metadata(monkeypatch, lengths, hidden):
    engine, _, _ = make_engine(monkeypatch)
    batch = Batch([req(i, n) for i, n in enumerate(lengths)], "prefill")
    batch.hidden_captor = object() if hidden else None
    before = batch.__dict__.copy()
    runner = engine.prefill_graph_runner
    assert not runner.can_use_cuda_graph(batch)
    assert not runner.order_batch(batch)
    assert batch.__dict__ == before

    engine._prepare_indices = Mock(return_value=(None, None))
    engine.attn_backend.prepare_prefill_graph_metadata.reset_mock()
    engine.prepare_batch(batch, SimpleNamespace(allocate=Mock(), prepare_batch=Mock()))
    engine.attn_backend.prepare_metadata.assert_called_once_with(batch)
    engine.attn_backend.prepare_prefill_graph_metadata.assert_not_called()
    assert [r.extend_len for r in batch.reqs] == lengths
    assert not batch.prefill_partition


@pytest.mark.parametrize("disable", [{"graph_bs": 0}, {"spec": True}, {"attention": False}, {"mode": "piecewise"}])
def test_prefill_graph_enable_gates(monkeypatch, disable):
    engine, _, handles = make_engine(monkeypatch, **disable)
    assert not PrefillGraphRunner.enabled_for(engine)
    assert not handles


@pytest.mark.parametrize("mode,budget,full_count,piece_count", [
    ("hybrid", 8192, 118, 4),
    ("hybrid", 1024, 118, 0),
    ("partition", 8192, 152, 0),
    ("piecewise", 8192, 0, 25),
])
def test_engine_prefill_modes_share_pool_and_route_by_length(monkeypatch, mode, budget, full_count, piece_count):
    engine, _, handles = make_engine(monkeypatch, mode="piecewise")
    engine.config.prefill_graph_mode = mode
    engine.config.max_prefill_tokens = budget
    engine.config.mixed_prefill_tokens = 128
    engine.config.model_config.vocab_size = 5
    engine.dtype = torch.bfloat16
    engine.model.model = SimpleNamespace(layers=SimpleNamespace(op_list=[]))
    pool = engine.decode_graph_runner.pool

    def check_full_capture(*_):
        assert engine.ctx.piecewise_graph_runner is None

    def make_piecewise(*args, **kwargs):
        assert len(handles) == full_count
        runner = PiecewiseGraphRunner(*args, **kwargs)
        runner.graphs = {n: object() for n in runner.buckets}
        runner.warmup = Mock()
        return runner

    engine.attn_backend.make_prefill_capture.side_effect = check_full_capture
    monkeypatch.setattr("logssms.engine.engine.PiecewiseGraphRunner", make_piecewise)
    monkeypatch.setattr("logssms.engine.piecewise_graph.logger.warning_rank0", lambda _: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    engine._init_prefill_graphs()

    full, piece = engine.prefill_graph_runner, engine.piecewise_graph_runner
    assert engine.ctx.piecewise_graph_runner is piece
    assert engine.mixed_graph_runner.pool is pool
    assert len(handles) == full_count and all(handle is pool for handle in handles)
    if full is not None:
        assert full.pool is pool
        assert full.logits_buf is engine.mixed_graph_runner.logits_buf
        assert full.can_use_cuda_graph(Batch([req(1, 1024)], "prefill"))
        assert full.can_use_cuda_graph(Batch([req(1, 1025)], "prefill")) == (mode == "partition")
    if piece_count:
        assert piece.pool is pool and len(piece.buckets) == piece_count
        piece.warmup.assert_called_once_with(engine)
        assert piece.can_use_cuda_graph(Batch([req(1, 1024)], "prefill")) == (mode == "piecewise")
        for n in (1025, 2048, 2049):
            assert piece.can_use_cuda_graph(Batch([req(1, n)], "prefill")) == (n <= 2048)
    else:
        assert piece is None


def test_all_chunked_prefill_does_not_call_sampler():
    engine = object.__new__(Engine)
    engine.sampler = Mock()
    batch = Batch([req(1, 32, chunked=True)], "prefill")
    batch.sample_req_indices = torch.empty(0, dtype=torch.int64)
    assert engine._sample_batch(torch.empty(0, 5), batch, None).tolist() == [-1]
    engine.sampler.sample.assert_not_called()


def test_mixed_and_prefill_replay_share_graph_memory_and_logits(monkeypatch):
    engine, logits, pools = make_engine(monkeypatch, policy="mixed")
    engine.config.mixed_prefill_tokens = 128
    engine.kv_cache = engine.ctx.kv_cache
    engine.attn_backend.make_mixed_capture = Mock()
    engine.attn_backend.prepare_mixed_metadata = Mock()
    engine.attn_backend.prepare_mixed_replay = Mock()
    monkeypatch.setattr("logssms.engine.mixed_graph.make_batch_mapping", fake_mapping)
    monkeypatch.setattr("logssms.engine.mixed_graph.logger.info_rank0", lambda _: None)
    mixed = MixedGraphRunner(engine, logits)
    assert mixed.pool == engine.prefill_graph_runner.pool == engine.decode_graph_runner.pool
    assert all(handle == mixed.pool for handle in pools)
    capture = mixed.graphs[2, (16,)]
    result = mixed.replay(capture.batch)
    assert capture.graph.launches == 1
    assert result.shape == (2, 5) and result.data_ptr() == logits.data_ptr()


def test_flashinfer_prefill_graph_reuses_workspace_without_mixed(monkeypatch):
    from dataclasses import dataclass

    @dataclass
    class Metadata:
        seq_lens_cpu: torch.Tensor
        page_size: int
        wrapper: object
        cu_seqlens_q_gpu: torch.Tensor
        initialized: bool = False
        physical_indices: torch.Tensor | None = None
        plan_cpu_ms: dict | None = None

    workspace = torch.empty(10)
    shared = SimpleNamespace(_int_workspace_buffer=object(), _pin_memory_int_workspace_buffer=object(),
                             _kv_lens_buffer=object())
    factory = Mock(side_effect=lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(BatchPrefillWithPagedKVCacheWrapper=factory))
    backend = object.__new__(fi.FlashInferBackend)
    backend.device = torch.device("cpu")
    backend.prefill_wrapper, backend.float_workspace_buffer = shared, workspace
    backend.max_graph_bs, backend.segmented_kv = 4, True
    backend.kvcache = SimpleNamespace(kv_index_rows=2)
    backend._graph_physical_indices = {}
    backend._initialize_metadata_once = Mock()
    metadata = Metadata(torch.ones(3), 16, shared, torch.zeros(3))
    capture = SimpleNamespace(attn_metadata=metadata)
    backend.make_prefill_capture(capture, 1024)
    backend.prepare_prefill_replay(capture, SimpleNamespace(attn_metadata=metadata))
    wrapper = capture.attn_metadata.wrapper
    assert factory.call_args.args[0] is workspace and factory.call_args.kwargs["use_cuda_graph"]
    assert wrapper._int_workspace_buffer is shared._int_workspace_buffer
    assert wrapper._pin_memory_int_workspace_buffer is shared._pin_memory_int_workspace_buffer
    assert backend._mixed_wrappers[1] is None and backend._mixed_float_workspaces[1] is None
    assert capture.attn_metadata.physical_indices is backend._graph_physical_indices["mixed_prefill"]
    assert backend._initialize_metadata_once.call_args.args[0].wrapper is wrapper
