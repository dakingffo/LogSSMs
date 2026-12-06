from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from logssms.cache import CacheResources
from logssms.cache.logstate.frame_pool import MHALogStatePool
from logssms.cache.logstate.manager import LogStateCacheManager
from logssms.core import Batch
from tests.core.test_logstate_cache_manager import _cpu_copy_states as _cpu_copy_states
from tests.core.test_logstate_cache_manager import _stub_cpu_kernels, new_req


def make_manager(
    g=32,
    frames=96,
    device="cpu",
    max_seq_len=512,
    value_head_ratio=1,
    dtype=torch.bfloat16,
    enable_merge_adjustment=False,
    enable_hit_materialization=False,
):
    dev = torch.device(device)
    pool = MHALogStatePool(
        num_frames=frames,
        page_size=g,
        granularity=g,
        num_attention_layers=1,
        num_kv_heads=1,
        head_dim=64,
        num_linear_layers=1,
        num_key_heads=1,
        num_value_heads=value_head_ratio,
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=(2 + value_head_ratio) * 128,
        state_len=3,
        device=dev,
        dtype=dtype,
    )
    _stub_cpu_kernels(pool)
    resources = CacheResources(
        pool,
        torch.zeros(5, max_seq_len, dtype=torch.int32, device=dev),
        pool,
        torch.full((5, max_seq_len), -1, dtype=torch.int32, device=dev),
        torch.full((5, 1), -1, dtype=torch.int32, device=dev),
    )
    return LogStateCacheManager(
        num_pages=frames - 1,
        num_states=frames // 8,
        num_work_states=5,
        page_size=g,
        resources=resources,
        granularity=g,
        enable_merge_adjustment=enable_merge_adjustment,
        enable_hit_materialization=enable_hit_materialization,
    )


def fill(manager, req):
    manager.allocate([req], phase="prefill")
    manager.prepare_batch(Batch([req], "prefill"))
    req.cached_len = req.device_len
    manager.cache_req(req, finished=True)


def test_active_prefix_survives_split_and_suffix_id_reuse():
    manager = make_manager(enable_merge_adjustment=True)
    tokens = torch.arange(96, dtype=torch.int32)
    active = new_req(manager, tokens[:64], uid=0, table_idx=0, max_tokens=32)
    manager.allocate([active], phase="prefill")
    manager.prepare_batch(Batch([active], "prefill"))
    active.cached_len = active.device_len
    manager.cache_req(active, finished=False)
    original_node = active.cache_handle.node_id

    fill(manager, new_req(manager, tokens, uid=1, table_idx=1))
    assert manager.prefix_cache.match_prefix(tokens).cuda_handle.node_id == original_node
    branch = torch.cat((tokens[:64], tokens[64:] + 100))
    pending = new_req(manager, branch, uid=2, table_idx=2)
    assert pending.cache_handle.cached_len == 64
    assert pending.cache_handle.node_id != original_node

    result = manager._core["plan_and_apply_eviction"](
        manager._allocator.free_frames + 1, 0, 0,
    )
    assert result["ok"] and not result["has_materialization"]
    manager._execute_eviction_gpu_cmds(result)
    unrelated = torch.arange(200, 232, dtype=torch.int32)
    fill(manager, new_req(manager, unrelated, uid=3, table_idx=3))
    assert manager.prefix_cache.match_prefix(unrelated).cuda_handle.node_id == original_node

    manager.begin_prefill_admission(((active, 0),), ())
    manager.cache_req(active, finished=True)
    fill(manager, pending)
    manager.check_integrity()


@pytest.mark.parametrize(
    "count,expected_ckpts,expected_logs",
    [
        (1, 0, 1),
        (2, 1, 0),
        (3, 1, 1),
        (4, 2, 0),
        (8, 4, 0),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_prefill_materializes_complete_log_groups(count, expected_ckpts, expected_logs, enabled):
    manager = make_manager(enable_hit_materialization=enabled)
    assert manager.logstate_pool.allocator.checkpoint_log_count == 2
    tokens = torch.arange(count * 32, dtype=torch.int32)
    first = new_req(manager, tokens, uid=0, table_idx=0)
    fill(manager, first)
    second = new_req(manager, torch.cat((tokens, torch.tensor([999], dtype=torch.int32))), uid=1, table_idx=1)
    assert second.cached_len == len(tokens)
    manager.allocate([second], phase="prefill")
    with patch.object(manager._construction, "restore", wraps=manager._construction.restore) as restore:
        manager.prepare_batch(Batch([second], "prefill"))
    snap = manager.layout_snapshot()
    if enabled:
        assert snap["checkpoint"] == expected_ckpts
        assert snap["log"] == expected_logs
    else:
        assert snap["checkpoint"] == 0
        assert snap["log"] == count
    restore.assert_called_once()
    [task] = restore.call_args.args[0]
    assert task.output_slot == manager.work_state_table[second.table_idx, 0].item()
    if not enabled:
        assert len(task.logs) == count and sum(length for _, _, length in task.logs) == len(tokens)
    manager.cache_req(second, finished=True)
    manager.check_integrity()


@pytest.mark.parametrize("g", [16, 32, 64])
def test_complete_base_groups_and_tail_are_model_sized(g):
    manager = make_manager(g=g, frames=192, enable_hit_materialization=True)
    n = manager._allocator.materialize_log_count
    count = 3 * n + 1
    tokens = torch.arange(count * g, dtype=torch.int32)
    fill(manager, new_req(manager, tokens, uid=0, table_idx=0))
    req = new_req(manager, torch.cat((tokens, torch.tensor([999], dtype=torch.int32))), uid=1, table_idx=1)
    manager.allocate([req], phase="prefill")
    manager.prepare_batch(Batch([req], "prefill"))
    snap = manager.layout_snapshot()
    assert snap["checkpoint"] == 3
    assert snap["log"] == 1
    manager.cache_req(req, finished=True)
    manager.check_integrity()


@pytest.mark.parametrize("g", [16, 32])
def test_pressure_materializes_published_logs_on_an_active_kv_path(g):
    manager = make_manager(g=g, frames=192, max_seq_len=1024)
    prefill = manager._allocator.materialize_log_count * g
    req = new_req(manager, torch.arange(prefill, dtype=torch.int32), max_tokens=4 * g)
    manager.allocate([req], phase="prefill")
    manager.prepare_batch(Batch([req], "prefill"))
    req.cached_len = req.device_len
    manager.cache_req(req, finished=False)
    original_kv = manager.page_table[req.table_idx, :prefill].clone()

    def reclaim_one_frame():
        result = manager._core["plan_and_apply_eviction"](manager._allocator.free_frames + 1, 0, 0)
        assert result["ok"] and result["has_materialization"]
        manager._execute_eviction_gpu_cmds(result)
        assert manager.eviction_stats()["evicted_kv_tokens"] == 0

    reclaim_one_frame()
    assert manager.layout_snapshot()["checkpoint"] == 1

    for begin in range(prefill, prefill + 2 * g, g):
        end = begin + g
        req.input_ids = torch.arange(end, dtype=torch.int32)
        req.cached_len, req.device_len = begin, end
        manager.allocate([req], phase="decode")
        req.cached_len = end - 1
        if g == 32:
            # The first 16-token chunk has already flushed into Work State.
            manager._decode_state[req.table_idx][2] = begin + 16
        batch = Batch([req], "decode")
        batch.padded_reqs = batch.reqs
        manager.prepare_batch(batch)
        req.cached_len = end
        manager.publish_completed_decode(batch)
        assert manager.prefix_cache.match_prefix(req.input_ids).cuda_handle.cached_len == end
        reclaim_one_frame()
        assert torch.equal(manager.page_table[req.table_idx, :prefill], original_kv)
        assert manager.prefix_cache.match_prefix(req.input_ids).cuda_handle.cached_len == end

    manager.cache_req(req, finished=True)
    manager.check_integrity()
