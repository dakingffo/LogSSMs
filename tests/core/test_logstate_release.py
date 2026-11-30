"""CPU coverage of release IDs and cache eviction."""

from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch
from tests.core.test_logstate_cache_manager import make_manager


@pytest.mark.parametrize("lazy", [False, True])
def test_return_slots_releases_owned_frames(lazy):
    manager = make_manager()
    pool = manager.logstate_pool
    frames, logs, works = pool.reserve(kv=2, logs=2, works=1)
    states = logs + works
    with manager.lazy_free_region() if lazy else nullcontext():
        manager._return_slots(frames, states)
        if lazy:
            assert set(frames) <= pool.allocator.allocated_kv
            assert set(logs + works) <= pool.allocator.allocated_slots
    assert not set(frames) & pool.allocator.allocated_kv
    assert not set(logs + works) & pool.allocator.allocated_slots
    manager.check_integrity()


@pytest.mark.parametrize("exceptional", [False, True])
def test_lazy_release_snapshots_lists_and_flushes_once(exceptional):
    manager = make_manager()
    pool = manager.logstate_pool
    frames, logs, _ = pool.reserve(kv=2, logs=2)
    kv_frames = frames.copy()
    states = logs.copy()
    with (
        patch.object(pool, "release_kv", wraps=pool.release_kv) as release_kv,
        patch.object(pool, "release_slots", wraps=pool.release_slots) as release_slots,
    ):
        with pytest.raises(ValueError, match="body") if exceptional else nullcontext():
            with manager.lazy_free_region():
                manager._return_slots(kv_frames, [])
                manager._return_slots([], states)
                kv_frames.clear()
                states.clear()
                release_kv.assert_not_called()
                release_slots.assert_not_called()
                if exceptional:
                    raise ValueError("body")
        release_kv.assert_called_once_with(frames)
        release_slots.assert_called_once_with(logs)
    assert manager._lazy_free_pages is None
    assert manager._lazy_free_states is None
    manager.check_integrity()


def test_cpu_ids_need_no_tensor_construction_or_concatenation():
    manager = make_manager()
    with (
        patch("torch.tensor", side_effect=AssertionError("tensor construction")),
        patch("torch.cat", side_effect=AssertionError("tensor concatenation")),
        patch.object(manager.logstate_pool, "release_kv") as release_kv,
        patch.object(manager.logstate_pool, "release_slots") as release_slots,
    ):
        with manager.lazy_free_region():
            manager._return_slots([1], [7])
            manager._return_slots([2], [8])
        release_kv.assert_called_once_with([1, 2])
        release_slots.assert_called_once_with([7, 8])
        release_kv.reset_mock()
        release_slots.reset_mock()
        with manager.lazy_free_region():
            manager._return_slots([], [])
        release_kv.assert_not_called()
        release_slots.assert_not_called()


def test_pure_eviction_releases_slots_immediately():
    manager = make_manager()
    pool = manager.logstate_pool
    _, logs, _ = pool.reserve(logs=1)
    pool.reserve(kv=pool.allocator.free_frames)
    with patch.object(pool, "construct_checkpoint") as construct:
        manager._execute_eviction_gpu_cmds({
            "retired_slots": torch.tensor(logs, dtype=torch.int32),
            "has_materialization": False,
            "has_active": False,
        })
        construct.assert_not_called()
    assert pool.reserve(logs=1) is not None
    pool.allocator.check_integrity()
