from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch
import pytest

from logssms.engine import piecewise_graph


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("min_tokens", [1, 5])
@pytest.mark.parametrize("fail", [False, True])
def test_complete_piecewise_forward_after_capture(monkeypatch, hybrid, fail, min_tokens):
    active = []
    forwarded = []
    prepared = []
    released = []
    runner = object.__new__(piecewise_graph.PiecewiseGraphRunner)
    runner.enabled = True
    runner.graphs = {object(): object()}
    runner.min_tokens = min_tokens
    runner.buckets = [n for n in (1, 2, 4, 8) if n >= min_tokens]
    runner.replays, runner.padded_tokens = 5, 7

    @contextmanager
    def storage(engine, lengths):
        active.append(tuple(lengths))
        try:
            yield
        finally:
            released.append(active.pop())

    @contextmanager
    def forward_batch(batch):
        assert batch.is_prefill
        assert len(batch.input_ids) == sum(active[-1])
        assert len(batch.sample_indices) == len(active[-1])
        yield

    def forward():
        forwarded.append(active[-1])
        runner.replays += 1
        runner.padded_tokens += 1
        if fail:
            raise RuntimeError("forward failed")

    monkeypatch.setattr(piecewise_graph, "_warmup_storage", storage)
    monkeypatch.setattr(piecewise_graph.logger, "info_rank0", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(piecewise_graph, "make_batch_mapping", lambda packet, *_args, **_kw: (
        torch.arange(packet.num_tokens),
        (torch.zeros(packet.num_tokens), torch.zeros(packet.num_tokens)),
        torch.arange(packet.num_tokens),
    ))
    engine = SimpleNamespace(
        piecewise_graph_runner=runner, max_seq_len=8, stream=None, device=torch.device("cpu"),
        config=SimpleNamespace(cache_type="logstate" if hybrid else "radix",
                               model_config=SimpleNamespace(is_hybrid=hybrid),
                               cache_config=SimpleNamespace(prefill_alignment=32), max_running_req=4),
        ctx=SimpleNamespace(page_table=None, forward_batch=forward_batch),
        kv_cache=SimpleNamespace(kv_page_size=32),
        attn_backend=SimpleNamespace(uses_paged_indices=True, prepare_metadata=lambda b: prepared.append(b)),
        linear_attn_backend=SimpleNamespace(prepare_metadata=lambda b: None),
        model=SimpleNamespace(forward=forward),
    )
    if fail:
        with pytest.raises(RuntimeError, match="forward failed"):
            runner.warmup(engine)
    else:
        runner.warmup(engine)
        assert {(n,) for n in runner.buckets} <= set(forwarded)
        assert all(min_tokens <= sum(case) <= 8 for case in forwarded)
        assert {len(case) for case in forwarded} == ({1, 2, 3, 4} if hybrid else {1})
    assert len(prepared) == len(forwarded)
    assert forwarded == released
    assert (runner.replays, runner.padded_tokens) == (5, 7)
    assert not active


@pytest.mark.parametrize("enabled, graphs", [(False, {1: object()}), (True, {})])
def test_warmup_skips_inactive_piecewise_runner(enabled, graphs):
    runner = object.__new__(piecewise_graph.PiecewiseGraphRunner)
    runner.enabled, runner.graphs = enabled, graphs
    runner.warmup(None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_warmup_storage_accepts_int32_state_indices():
    device = torch.device("cuda")
    pool = SimpleNamespace(
        conv_state=torch.ones((4, 2, 3), device=device),
        recurrent_state=torch.ones((4, 2, 4, 4), device=device),
    )
    pages = torch.full((1, 128), -1, dtype=torch.int32, device=device)
    states = pages.clone()
    free_states = torch.tensor([1, 3], dtype=torch.int32, device=device)
    engine = SimpleNamespace(
        device=device, config=SimpleNamespace(page_size=64),
        kv_cache=SimpleNamespace(kv_page_size=64),
        ctx=SimpleNamespace(page_table=pages, state_table=states,
                            work_state_table=None, linear_state=pool),
        cache_manager=SimpleNamespace(
            free_pages=torch.tensor([0, 64], dtype=torch.int32, device=device),
            free_states=free_states,
        ),
    )
    with piecewise_graph._warmup_storage(engine, (65,)):
        assert engine.ctx.state_table[0, :64].eq(1).all()
        assert engine.ctx.state_table[0, 64].item() == 3
        for tensor in (pool.conv_state, pool.recurrent_state):
            assert tensor[[1, 3]].eq(0).all()
            assert tensor[[0, 2]].eq(1).all()
    assert engine.ctx.page_table is pages
    assert engine.ctx.state_table is states
    assert free_states.dtype == torch.int32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fail", [False, True])
def test_warmup_storage_releases_frames_and_restores_tables(fail):
    from logssms.cache.logstate.frame_pool import MHALogStatePool

    device = torch.device("cuda")
    pool = MHALogStatePool(
        num_frames=128, page_size=64, granularity=32,
        num_attention_layers=1, num_kv_heads=1, head_dim=64,
        num_linear_layers=1, num_key_heads=2, num_value_heads=2,
        head_k_dim=32, head_v_dim=32, conv_dim=192, state_len=3,
        device=device, dtype=torch.bfloat16, recurrent_type="gdn",
    )
    tables = (torch.full((4, 128), -1, dtype=torch.int32, device=device),
              torch.full((4, 128), -1, dtype=torch.int32, device=device),
              torch.full((4, 1), -1, dtype=torch.int32, device=device))
    ctx = SimpleNamespace(page_table=tables[0], state_table=tables[1],
                          work_state_table=tables[2], linear_state=pool)
    engine = SimpleNamespace(ctx=ctx, kv_cache=pool, device=device,
                             config=SimpleNamespace(page_size=64))
    available = pool.allocator.free_frames
    try:
        with piecewise_graph._warmup_storage(engine, (65, 33)):
            mappings = torch.cat((ctx.page_table[0, :65], ctx.page_table[1, :33]))
            assert len(mappings.unique()) == 98
            assert pool.allocator.free_frames < available
            if fail:
                raise ValueError("test cleanup")
    except ValueError:
        assert fail
    assert pool.allocator.free_frames == available
    assert ctx.page_table is tables[0]
    assert ctx.state_table is tables[1]
    assert ctx.work_state_table is tables[2]
    assert all(bool((table == -1).all()) for table in tables)
