from dataclasses import replace

import pytest
import torch

from logssms.core import Batch
from tests.core.test_logstate_cache_manager import _cpu_copy_states as _cpu_copy_states
from tests.core.test_logstate_granule_manager import fill, make_manager, new_req


@pytest.mark.parametrize("online", [False, True])
def test_long_prompt_advances_and_publishes_under_pressure(online):
    g, chunk = 32, 128
    manager = make_manager(frames=132, max_seq_len=2048, enable_merge_adjustment=online)
    manager.max_prefill_tokens = chunk
    tokens = torch.arange(1536, dtype=torch.int32)
    req = new_req(manager, tokens)
    # Even the prompt alone would not fit fully expanded in this pool.
    assert manager._core["request_prefill_peak"](-1, 0, len(tokens), 16, len(tokens), 0) > 132
    for begin in range(0, len(tokens), chunk):
        end = begin + chunk
        part = replace(req, cached_len=begin, input_ids=tokens[:end])
        manager.allocate([part], phase="prefill")
        manager.prepare_batch(Batch([part], "prefill"))
        if end < len(tokens):
            manager.submit_prefill_chunks([part], None)
    req.cached_len = req.device_len
    manager.cache_req(req, finished=True)
    stats = manager.eviction_stats()
    assert stats["prefill_chunk_materializations"] > 0
    assert stats["prefill_chunk_merges"] > 0
    assert stats["evicted_kv_tokens"] == 0
    manager.check_integrity()
    handle = manager.prefix_cache.match_prefix(tokens).cuda_handle
    assert handle.cached_len == len(tokens)
    assert handle.recovery.base_checkpoint_slot is not None


def test_chunk_watermark_and_shared_prefix_survive_cross_request_pressure():
    frames = 240
    manager = make_manager(frames=frames)
    tokens = torch.arange(256, dtype=torch.int32)
    fill(manager, new_req(manager, tokens[:64], uid=0))
    req = new_req(manager, tokens, uid=1)
    assert req.cached_len == 64
    first = replace(req, input_ids=tokens[:160])
    manager.allocate([first], phase="prefill")
    manager.prepare_batch(Batch([first], "prefill"))
    second = replace(req, cached_len=160, input_ids=tokens)
    manager.allocate([second], phase="prefill")

    def reclaim():
        return manager._core["plan_and_apply_eviction"](
            manager._allocator.free_frames + 1, 0, 0, [], [], [],
        )

    assert not reclaim()["ok"]
    manager.submit_prefill_chunks([first], None)
    pending = manager._core["acquire_prefill"](
        2, 0, 0, True, False, 0, 0, -1, torch.empty(0, dtype=torch.int32),
        frames + 1, True, [], [], -1, -1,
    )
    assert not pending["admitted"]
    sibling = torch.cat([tokens[:96], tokens[96:160] + 1000])
    manager._core["prepare_prefill_protections"]([0, 1], [1, 2], [first.input_ids, sibling])
    ev = reclaim()
    cmd, = ev["active_cmds"]
    assert cmd["first_begin"] == 96 and cmd["last_end"] == 160
    manager._execute_eviction_gpu_cmds(ev)
    # Overlap can announce decode before the final prefill has been published.
    ev = manager._core["plan_and_apply_eviction"](
        manager._allocator.free_frames + 1, 0, 0, [0], [256], [1],
    )
    assert not ev["ok"]
    manager.prepare_batch(Batch([second], "prefill"))
    # Abort the unfinished second chunk, then reuse the same request row.
    second.cached_len = 160
    manager.free_to_cached(second)
    manager.cache_req(second, finished=True)
    assert manager.prefix_cache.match_prefix(sibling).cuda_handle.cached_len == 96
    assert manager.prefix_cache.match_prefix(tokens).cuda_handle.cached_len == 160
    fill(manager, new_req(manager, torch.arange(32, dtype=torch.int32) + 2000, uid=3))
    manager.check_integrity()


def test_pending_chunk_stays_reserved_between_batches():
    manager = make_manager(frames=192)
    manager.max_prefill_tokens = 64
    tokens = torch.arange(256, dtype=torch.int32)
    req = new_req(manager, tokens)
    chunk = replace(req, input_ids=tokens[:64])
    manager.allocate([chunk], phase="prefill")
    manager.prepare_batch(Batch([chunk], "prefill"))
    manager.submit_prefill_chunks([chunk], None)
    chunk.complete_to_device_len()
    visible = manager.begin_prefill_admission((), (chunk,))
    waiting = manager.begin_prefill_admission((), ())
    assert waiting.reserved == visible.reserved > 0
    assert waiting.inflight_prefill == (chunk,)
    manager.free_to_cached(chunk)
    manager.cache_req(chunk, finished=True)
    assert manager.begin_prefill_admission((), ()).reserved == 0
    manager.check_integrity()


def test_selected_chunk_waits_for_its_producer_before_construction():
    from unittest.mock import Mock, patch

    manager = make_manager(frames=160)
    tokens = torch.arange(256, dtype=torch.int32)
    req = new_req(manager, tokens)
    chunk = replace(req, input_ids=tokens[:128])
    manager.allocate([chunk], phase="prefill")
    manager.prepare_batch(Batch([chunk], "prefill"))
    manager.submit_prefill_chunks([chunk], None)
    event, stream = object(), Mock()
    manager._submitted_chunks[0] = (chunk, event)
    ev = manager._core["plan_and_apply_eviction"](manager._allocator.free_frames + 1, 0, 0, [], [], [])
    assert ev["active_cmds"]
    build = manager.logstate_pool.construct_checkpoints_batch

    def check_order(*args):
        stream.wait_event.assert_called_once_with(event)
        return build(*args)

    with patch("torch.cuda.current_stream", return_value=stream), patch.object(
        manager.logstate_pool, "construct_checkpoints_batch", side_effect=check_order
    ):
        manager._execute_eviction_gpu_cmds(ev)
    assert manager._submitted_chunks[0] == (chunk, None)
    chunk.complete_to_device_len()
    manager.cache_req(chunk, finished=True)
    manager.check_integrity()
