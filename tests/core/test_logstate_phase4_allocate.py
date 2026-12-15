from threading import local
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from logssms.cache.logstate.frame_pool import MHALogStatePool
from logssms.cache.logstate.manager import LogStateCacheManager
from logssms.utils import torch_utils
from tests.core.test_logstate_granule_manager import make_manager


def test_device_vectors_and_pool_writes():
    manager = make_manager()
    pool = manager.logstate_pool
    left, empty, right = torch_utils.make_device_vectors([[1, 2], [], [3]], pool.device, dtype=torch.int64)
    assert (left.tolist(), empty.tolist(), right.tolist()) == ([1, 2], [], [3])
    assert all(t.dtype == torch.int64 and t.ndim == 1 for t in (left, empty, right))
    assert left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()

    pool.kv_frame_table = torch.full((4, 2), -1, dtype=torch.int32)
    pool.write_kv_descriptors(torch.tensor([3, 1], dtype=torch.int32), torch.tensor([[6, 7], [2, 3]], dtype=torch.int32))
    pool.write_kv_descriptors(torch.empty(0, dtype=torch.int32), torch.empty((0, 2), dtype=torch.int32))
    assert pool.kv_frame_table.tolist() == [[-1, -1], [2, 3], [-1, -1], [6, 7]]

    _, logs, works = pool.reserve(logs=1, works=2)
    pool.storage.fill_(42)
    pool.zero_work_slots(works)
    for slot in works:
        record = pool.allocator.slot(slot)
        frames = [*record.payload, *record.conv[0]]
        assert not pool.storage[frames].any()
    assert (pool.storage[list(pool.allocator.slot(logs[0]).payload)] == 42).all()


def test_pinned_staging_reuse_growth_and_event_gate(monkeypatch):
    event = Mock()
    event.query.side_effect = [False, True]
    stream = object()
    original_empty = torch.empty
    original_to = torch.Tensor.to
    sizes = []

    def empty(size, *, pin_memory, **kwargs):
        assert pin_memory
        sizes.append(size)
        return original_empty(size, **kwargs)

    def copy(host, device, *, non_blocking):
        assert device == torch.device("cuda:0") and non_blocking
        return host.clone()

    monkeypatch.setattr(torch_utils, "_host_staging", local())
    monkeypatch.setattr(torch_utils, "_HOST_STAGING_CAPACITY", 1)
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "to", copy)
    a, = torch_utils.make_device_vectors([[1, 2, 3]], "cuda:0")
    b, = torch_utils.make_device_vectors([[4, 5, 6, 7]], "cuda:0")
    c, = torch_utils.make_device_vectors([[8]], "cuda:0")
    monkeypatch.setattr(torch.Tensor, "to", original_to)
    assert (a.tolist(), b.tolist(), c.tolist()) == ([1, 2, 3], [4, 5, 6, 7], [8])
    assert sizes == [3, 6]
    event.synchronize.assert_called_once()
    assert event.record.call_count == 3


def _run_construction(works, monkeypatch, *, cuda_branch=False):
    state = {1: torch.tensor([10, 20]), 2: torch.tensor([30, 40])}
    conv = {s: torch.tensor([[s, s + 1], [s + 2, s + 3]]) for s in range(10, 16)}

    def restore(pool, chains):
        for base, logs, work in chains:
            state[work] = state.get(base, torch.zeros(2, dtype=torch.int64)) + sum(s for s, _, _ in logs)

    def write_groups(groups, sources):
        copy_states(sources, [group[-1] for group in groups])
        return [group[0] for group in groups]

    def copy_states(sources, destinations):
        for src, dst in zip(sources, destinations, strict=True):
            state[dst] = state[src].clone()

    def copy_conv(src, src_g, dst, dst_g=0):
        assert src_g == dst_g == 0
        conv[dst] = conv[src].clone()

    def copy_conv_batch(pool, sources, src_g, destinations, dst_g):
        for values in zip(*(t.tolist() for t in (sources, src_g, destinations, dst_g)), strict=True):
            copy_conv(*values)

    pool = SimpleNamespace(
        device=torch.device("cuda:0" if cuda_branch else "cpu"), _maint_stream=None,
        kernels=SimpleNamespace(restore=Mock(side_effect=restore), copy_conv=Mock(side_effect=copy_conv_batch)),
        _write_materialized_groups=Mock(side_effect=write_groups), copy_states=Mock(side_effect=copy_states),
        copy_conv_snapshot=Mock(side_effect=copy_conv), allocator=SimpleNamespace(release_retirement=Mock()),
    )
    if cuda_branch:
        monkeypatch.setattr("logssms.cache.logstate.frame_pool.make_device_vectors",
                            lambda values, device: torch_utils.make_device_vectors(values, "cpu"))
    tasks = [
        (None, [(10, 0, 32), (11, 0, 32)], (10, 11), False),
        (1, [(12, 0, 32)], (12,), True),
        (None, [(13, 0, 32), (14, 0, 32)], (13, 14), False),
        (2, [(15, 0, 32)], (15,), True),
    ]
    MHALogStatePool.construct_checkpoints_batch(pool, tasks, works)
    return pool, [state[s] for s in (1, 2, 11, 14)], [conv[s] for s in (1, 2, 11, 14)]


def test_pressure_checkpoint_batch_matches_single_work_slot(monkeypatch):
    serial, expected_state, expected_conv = _run_construction(20, monkeypatch)
    parallel, states, convs = _run_construction([20, 21, 22, 23], monkeypatch, cuda_branch=True)
    assert serial.kernels.restore.call_count == 4
    assert serial._write_materialized_groups.call_count == 2
    parallel.kernels.restore.assert_called_once()
    parallel._write_materialized_groups.assert_called_once_with([(10, 11), (13, 14)], [20, 22])
    parallel.copy_states.assert_called_once_with([21, 23], [1, 2])
    parallel.kernels.copy_conv.assert_called_once()
    parallel.copy_conv_snapshot.assert_not_called()
    for actual, expected in zip(states + convs, expected_state + expected_conv, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert parallel.allocator.release_retirement.call_args_list == serial.allocator.release_retirement.call_args_list


@pytest.mark.parametrize(("frames", "expected"), [(96, 1), (512, 4)])
def test_reserved_pressure_slots_integrity(frames, expected):
    manager = make_manager(frames=frames)
    assert len(manager._pressure_work_slots) == expected
    assert manager._pressure_work_slots[0] == manager._pressure_work_slot
    manager.check_integrity()


def test_pressure_workspace_preserves_cache_budget_and_ids(monkeypatch):
    manager = make_manager(frames=512)
    pool = manager.logstate_pool
    monkeypatch.setattr("logssms.cache.logstate.frame_pool._PRESSURE_WORK_SLOTS", 1)
    baseline = make_manager(frames=512).logstate_pool
    assert pool.allocator.free_frames == baseline.allocator.free_frames
    assert pool.allocator.kv_page_capacity == baseline.allocator.kv_page_capacity
    assert pool.reserve(kv=1, logs=2, works=1) == baseline.reserve(kv=1, logs=2, works=1)

    extra = manager._pressure_work_slots[1:]
    allocator = pool.allocator
    work_frames = allocator.payload_frames + allocator.conv_frames
    assert pool.storage.size(0) == allocator.num_frames + len(extra) * work_frames
    for i, slot in enumerate(extra):
        assert slot == allocator.descriptor_slots + i
        record = allocator.slot(slot)
        assert record.kind == "work"
        assert (*record.payload, *record.conv[0]) == tuple(range(
            allocator.num_frames + i * work_frames, allocator.num_frames + (i + 1) * work_frames,
        ))
    slots = torch.tensor(extra, dtype=torch.int64)
    values = torch.ones((len(extra), 1, 128, 128), dtype=pool.state_dtype)
    pool.write_states(slots, 0, values)
    torch.testing.assert_close(pool.read_states(slots, 0), values, rtol=0, atol=0)
    pool.allocator.check_integrity()


def test_decode_allocates_subset_and_evicts_with_full_batch():
    reqs = [
        SimpleNamespace(table_idx=0, device_len=33, max_device_len=128, cached_len=32,
                        confirmed_decode_prefix_len=31, can_decode=True, extend_len=1),
        SimpleNamespace(table_idx=1, device_len=29, max_device_len=128, cached_len=28,
                        confirmed_decode_prefix_len=27, can_decode=True, extend_len=1),
    ]
    fail = dict(ok=False, needed=1, fresh_work_slots=torch.empty(0, dtype=torch.int32))
    success = dict(ok=True, needed=1, regions=torch.tensor([[0, 32, 64, 64, 1]], dtype=torch.int32),
                   slot_indices=torch.empty(0), payload=torch.empty(0), conv=torch.empty(0), decay=torch.empty(0))
    ev = dict(ok=True)
    allocate = Mock(side_effect=[fail, success])
    evict = Mock(return_value=ev)
    manager = SimpleNamespace(
        _decode_state={row: [0, 32, 16, 0, 128] for row in range(2)},
        _sync_clock=Mock(), page_size=32, page_table=torch.zeros(2, 128, dtype=torch.int32),
        state_table=torch.full((2, 128), -1, dtype=torch.int32), _execute_eviction_gpu_cmds=Mock(),
        logstate_pool=SimpleNamespace(segmented_kv=False, write_descriptors_packed=Mock()),
        _core={"try_allocate_batch": allocate, "plan_and_apply_eviction": evict,
               "begin_reclaim": Mock(), "end_reclaim": Mock()},
    )
    manager._reclaim = lambda: LogStateCacheManager._reclaim(manager)
    LogStateCacheManager.allocate(manager, reqs, phase="decode")
    assert len(allocate.call_args_list) == 2
    for attempt in allocate.call_args_list:
        assert attempt.args == ([0], [33], [128], [32], 128)
    evict.assert_called_once_with(1, 1, 0, [0, 1], [31, 27], [1, 1])
    manager._core["begin_reclaim"].assert_called_once_with()
    manager._core["end_reclaim"].assert_called_once_with()
    manager._execute_eviction_gpu_cmds.assert_called_once_with(ev)
    assert manager._decode_state == {0: [32, 64, 16, 0, 128], 1: [0, 32, 16, 0, 128]}
    assert manager.page_table[0, 32:64].tolist() == list(range(64, 96))
    LogStateCacheManager.allocate(manager, reqs, phase="decode")
    assert allocate.call_count == 2
