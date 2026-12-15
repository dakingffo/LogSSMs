from unittest.mock import Mock, call, patch

import torch

from logssms.core import Batch
from tests.core.test_logstate_cache_manager import _cpu_copy_states as _cpu_copy_states
from tests.core.test_logstate_granule_manager import fill, make_manager, new_req


def plan(manager, deficit, rows=(), completed=0):
    # This fixture uses one frame per KV page. Request exactly the extra frame credit.
    assert manager._allocator.kv_frames_per_page == 1
    return manager._core["plan_and_apply_eviction"](
        manager._allocator.free_frames + deficit, 0, 0,
        list(rows), [completed] * len(rows), [1] * len(rows),
    )


def test_batch_active_rows_and_release_once():
    manager = make_manager(frames=192)
    pool = manager.logstate_pool
    reqs = []
    for row in range(2):
        req = new_req(manager, torch.arange(192) + row * 1000, uid=row, table_idx=row)
        manager.allocate([req], phase="prefill")
        manager.prepare_batch(Batch([req], "prefill"))
        reqs.append(req)

    # After two log groups per row, both a checkpoint merge and another log
    # group are available on each row. Only one may update that row per plan.
    for expected_logs in (True, True, False):
        before = pool.allocator.free_frames
        ev = plan(manager, 2 if expected_logs else 30, (0, 1), 192)
        assert ev["ok"] and not ev["mat_cmds"]
        cmds = ev["active_cmds"]
        assert sorted(cmd["table_idx"] for cmd in cmds) == [0, 1]
        assert all(bool(cmd["log_slots"].shape[0]) == expected_logs for cmd in cmds)
        assert not ev["retired_slots"].shape[0]
        sources = [s for cmd in cmds for s in torch.from_dlpack(cmd["sources"]).tolist()]
        with (
            patch.object(pool, "construct_checkpoints_batch", wraps=pool.construct_checkpoints_batch) as build,
            patch.object(pool, "release_slots", wraps=pool.release_slots) as release,
        ):
            manager._execute_eviction_gpu_cmds(ev)
            release.assert_called_once_with(sources)
            if expected_logs:
                build.assert_called_once()
                assert len(build.call_args.args[0]) == 2
                for cmd in cmds:
                    assert (manager.state_table[cmd["table_idx"], cmd["first_begin"]:cmd["last_end"]] == -1).all()
            else:
                build.assert_not_called()
        assert pool.allocator.free_frames - before == (2 if expected_logs else 10)

    assert manager.eviction_stats()["materializations"] == 4
    for req in reqs:
        req.cached_len = req.device_len
        manager.cache_req(req, finished=True)
    manager.check_integrity()


def test_batch_tree_nodes_and_attach_before_dropping():
    manager = make_manager(frames=192)
    pool = manager.logstate_pool
    for row in range(2):
        fill(manager, new_req(manager, torch.arange(192) + row * 1000, uid=row, table_idx=row))
    # Seed the first checkpoint on each branch, leaving two more groups per node.
    for _ in range(2):
        ev = plan(manager, 1)
        assert len(ev["mat_cmds"]) == 1
        manager._execute_eviction_gpu_cmds(ev)

    before = pool.allocator.free_frames
    ev = plan(manager, 30)
    mats = ev["mat_cmds"]
    assert len(mats) == len({m["owner_nid"] for m in mats}) == 2
    assert not ev["retired_slots"].shape[0]
    sources = [s for m in mats for s in torch.from_dlpack(m["slots"]).tolist()[:-1]]
    finish = manager._core["finish_pressure_materializations"]
    with (
        patch.object(pool, "construct_checkpoints_batch", wraps=pool.construct_checkpoints_batch) as build,
        patch.object(pool, "release_slots", wraps=pool.release_slots) as release,
        patch.dict(manager._core, finish_pressure_materializations=Mock(wraps=finish)),
    ):
        manager._execute_eviction_gpu_cmds(ev)
        build.assert_called_once()
        assert len(build.call_args.args[0]) == 2
        manager._core["finish_pressure_materializations"].assert_called_once()
        release.assert_called_once_with(sources)
    assert pool.allocator.free_frames - before == 2
    assert manager.layout_snapshot()["checkpoint"] == 4
    assert manager.eviction_stats()["pressure_dropped_checkpoints"] == 0
    manager.check_integrity()

    ev = plan(manager, 30)
    assert ev["retired_slots"].shape[0] > 0
    manager._execute_eviction_gpu_cmds(ev)
    assert manager.eviction_stats()["pressure_dropped_checkpoints"] > 0
    manager.check_integrity()


def test_exclude_parent_logs_needed_for_child_replay():
    manager = make_manager(frames=192)
    tokens = torch.arange(128, dtype=torch.int32)
    fill(manager, new_req(manager, tokens))
    # An insertion ending inside this existing edge splits it at the boundary.
    manager._core["tree_insert_raw"](tokens, manager.page_table[0, :128], [], 64)
    assert len(manager._core["tree_nodes_summary"]()["nodes"]) == 2

    # Both nodes have a complete log group. Replaying the child reads the
    # parent's group, so the two conversions must finish in separate rounds.
    for _ in range(2):
        ev = plan(manager, 30)
        assert ev["ok"] and len(ev["mat_cmds"]) == 1
        manager._execute_eviction_gpu_cmds(ev)
        manager.check_integrity()


def test_two_eligible_groups_on_same_node():
    manager = make_manager(frames=192)
    pool = manager.logstate_pool
    fill(manager, new_req(manager, torch.arange(192)))
    # Materialize the middle two logs. The leading and trailing pairs are now
    # distinct pressure candidates on the same node.
    entries, = manager._core["tree_nodes_summary"]()["entries"]
    slots = list(entries)[::5]
    middle = tuple(slots[2:4])
    accepted = manager._core["commit_hit_materializations"]([middle])
    assert list(accepted[0]) == list(middle)
    pool.construct_checkpoint(None, [(s, 0, 32) for s in slots[:4]],
                              manager._pressure_work_slot, middle)
    pool.release_slots(middle[:-1])
    manager.check_integrity()

    ev = plan(manager, 30)
    assert len(ev["mat_cmds"]) == 1
    assert not ev["retired_slots"].shape[0]
    manager._execute_eviction_gpu_cmds(ev)
    assert manager.layout_snapshot()["log"] == 2
    manager.check_integrity()


def test_maintenance_stream_waits_once_before_releasing_retirements():
    from contextlib import nullcontext

    manager = make_manager()
    pool = manager.logstate_pool
    events = Mock()
    work = manager._pressure_work_slot
    tasks = [(None, [(1, 0, 32)], (1,), False), (2, [(3, 0, 32)], (3,), True)]
    with (
        patch.object(pool, "_maint_stream", events.maintenance),
        patch.object(pool, "_maint_input_ready", events.ready),
        patch.object(pool, "_maint_done", events.done),
        patch("torch.cuda.current_stream", return_value=events.scheduler),
        patch("torch.cuda.stream", return_value=nullcontext()),
        patch.object(pool.kernels, "restore", events.restore),
        patch.object(pool, "_write_materialized_groups", events.materialize),
        patch.object(pool, "copy_states", events.copy_states),
        patch.object(pool, "copy_conv_snapshot", events.copy_conv),
        patch.object(pool.allocator, "release_retirement", events.release),
    ):
        events.materialize.return_value = ["retirement"]
        pool.construct_checkpoints_batch(tasks, work)
    assert events.mock_calls == [
        call.ready.record(events.scheduler),
        call.maintenance.wait_event(events.ready),
        call.restore(pool, [(None, [(1, 0, 32)], work)]),
        call.materialize([(1,)], [work]),
        call.restore(pool, [(2, [(3, 0, 32)], work)]),
        call.copy_states([work], [2]),
        call.copy_conv(3, 0, 2),
        call.done.record(events.maintenance),
        call.scheduler.wait_event(events.done),
        call.release("retirement"),
    ]
