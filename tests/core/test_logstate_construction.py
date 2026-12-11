from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from logssms.cache.logstate.manager import LogStateConstruction, RestoreTask
from logssms.cache.logstate.prefix_cache import LogStateEntry, LogStateKind


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_logstate_factory_loads_construction_only_on_cuda(monkeypatch, device):
    from logssms.cache.config import LogStateCacheConfig
    from logssms.cache.logstate import manager
    from logssms.kernel.linear_attention import logstate

    cache_manager = SimpleNamespace(device=torch.device(device), logstate_pool=object())
    monkeypatch.setattr(manager, "LogStateCacheManager", Mock(return_value=cache_manager))
    warmup = Mock()
    monkeypatch.setattr(logstate, "warmup_construction", warmup)
    config = SimpleNamespace(page_size=16, cache_config=LogStateCacheConfig())
    plan = manager.LogStateCachePlan(
        num_pages=8, num_tokens=128, max_seq_len=128, aligned_max_seq_len=128,
        linear_spec=None, num_states=8, num_work_states=2, state_units=1,
        num_frames=128, frame_bytes=512,
    )

    assert manager.LogStateCacheFactory().make_manager(config, plan, object()) is cache_manager
    if device == "cpu":
        warmup.assert_not_called()
    else:
        warmup.assert_called_once_with(cache_manager.logstate_pool)


def make_pool():
    return SimpleNamespace(
        device=torch.device("cpu"),
        copy_states=Mock(),
        kernels=SimpleNamespace(restore=Mock(), copy_conv=Mock()),
    )


@pytest.mark.parametrize("mode", ["empty", "direct", "replay", "mixed"])
def test_restore_submits_independent_tasks(mode):
    pool = make_pool()
    construction = LogStateConstruction(pool)
    direct = RestoreTask(20, 10, (), 10, 2, 0)
    logs = (
        LogStateEntry(1, LogStateKind.LOG, 64, 96),
        LogStateEntry(2, LogStateKind.LOG, 96, 128),
    )
    replay = [RestoreTask(21 + i, None if i == 0 else 10, logs, 2, 1, 0) for i in range(5)]
    tasks = {
        "empty": [],
        "direct": [direct],
        "replay": replay,
        "mixed": [replay[0], direct, *replay[1:]],
    }[mode]
    expected = [
        (task.base_slot, [(1, 0, 32), (2, 0, 32)], task.output_slot)
        for task in tasks
        if task.logs
    ]
    with (
        patch.object(pool, "copy_states") as copy,
        patch.object(pool.kernels, "restore") as restore,
        patch.object(pool.kernels, "copy_conv") as conv,
    ):
        construction.restore(tasks)

    if expected:
        restore.assert_called_once_with(pool, expected)
    else:
        restore.assert_not_called()
    if direct in tasks:
        copy.assert_called_once_with([10], [20])
    else:
        copy.assert_not_called()
    if tasks:
        conv.assert_called_once()
        assert [vector.tolist() for vector in conv.call_args.args[1:]] == [
            [task.source_conv_slot for task in tasks],
            [task.source_conv_granule for task in tasks],
            [task.output_slot for task in tasks],
            [task.output_conv_granule for task in tasks],
        ]
    else:
        conv.assert_not_called()


def test_restore_rejects_checkpoint_copy_without_base():
    pool = make_pool()
    construction = LogStateConstruction(pool)
    with pytest.raises(AssertionError):
        construction.restore([RestoreTask(20, None, (), 10, 0, 0)])
    pool.copy_states.assert_not_called()
