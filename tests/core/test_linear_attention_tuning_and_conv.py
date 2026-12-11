import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from logssms.kernel.linear_attention import tuning


def test_compute_capability_uses_the_tensor_device_and_caches(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: calls.append(i) or [(8, 9), (12, 0)][i])
    tuning._cuda_arch.cache_clear()
    try:
        assert not tuning.is_sm90_or_newer(torch.device("cpu"))
        assert not tuning.is_sm90_or_newer(torch.device("cuda:0"))
        assert tuning.is_sm90_or_newer("cuda:1")
        assert tuning.is_sm90_or_newer()
        assert tuning.is_sm90_or_newer(1)
        assert calls == [0, 1]
        assert tuning.is_sm90_or_newer("cpu", arch=(9, 0))
    finally:
        tuning._cuda_arch.cache_clear()


@pytest.mark.parametrize("arch", [80, 89])
def test_existing_launch_parameters(arch):
    for bs, baseline, fp32 in [
        (1, (32, 64, 4, 4), (64, 16, 1, 2)),
        (8, (64, 64, 1, 1), (64, 64, 2, 2)),
        (16, (64, 64, 1, 4), (32, 64, 2, 2)),
        (24, (64, 64, 1, 1), (64, 16, 1, 2)),
        (32, (64, 64, 1, 4), (32, 64, 2, 2)),
        (64, (64, 64, 1, 4), (32, 64, 2, 2)),
        (65, (64, 64, 1, 4), (64, 64, 1, 4)),
    ]:
        assert tuning.decode_config(bs, arch=arch) == baseline
        assert tuning.gdn_fp32_decode_config(bs, arch=arch) == fp32
    for bs, mamba_d128 in [
        (1, (128, 16, 4, 1)), (4, (64, 16, 1, 4)), (8, (128, 32, 1, 1)),
        (16, (64, 64, 1, 1)), (32, (128, 32, 1, 2)), (48, (64, 64, 1, 4)),
        (64, (128, 32, 1, 3)),
    ]:
        assert tuning.mamba2_decode_config(bs, 16, 256, 128, replay=True, arch=arch) == mamba_d128
    # Shared by Falcon-H1-3B (TP=1: 32 heads) via grid_heads
    assert tuning.mamba2_decode_config(16, 32, 256, 128, replay=True, arch=arch) == (128, 32, 1, 2)
    for chunks in (3, 4, 11, 12, 15, 16):
        assert tuning.prefill_config("output", chunks, arch=arch) == dict(
            BK=32, BV=32 if chunks < 4 else 64, num_warps=2 if chunks < 4 else 1, num_stages=3,
        )
        assert tuning.prefill_config("kkt", chunks, arch=arch) == dict(
            BK=32, num_warps=4 if chunks < 12 else 1, num_stages=3,
        )
        assert tuning.prefill_config("solve", chunks, arch=arch) == dict(
            DOT_PRECISION="ieee", num_warps=4 if chunks < 16 else 1, num_stages=2 if chunks < 16 else 3,
        )
        assert tuning.prefill_config("wy", chunks, arch=arch) == dict(num_warps=4 if chunks < 16 else 1, num_stages=3)
    assert tuning.prefill_state_config(4, 32, arch=arch) == dict(BV=64, num_warps=4, num_stages=2)
    assert tuning.prefill_state_config(1, 16, fp32_gdn=True, chunks=2, arch=arch) == dict(
        BV=32, num_warps=4, num_stages=2
    )
    assert tuning.gdn_generic_decode_config(1, 128, eager=True, arch=arch) == (16, 1, 3)
    assert tuning.gdn_slotted_decode_config(slotted=True, arch=arch) == (32, 1, 3)
    for heads, replay, eager in [
        (191, (64, 16, 4, 2), (128, 16, 1, 1)), (192, (32, 64, 2, 1), (64, 32, 1, 1)),
        (384, (32, 64, 2, 1), (64, 32, 1, 1)), (385, (32, 64, 2, 1), (64, 64, 1, 1)),
        (1152, (32, 64, 2, 1), (64, 64, 1, 1)), (1153, (128, 32, 1, 1), (256, 32, 2, 1)),
    ]:
        assert tuning.mamba2_decode_config(1, heads, 256, 64, replay=True, arch=arch) == replay
        assert tuning.mamba2_decode_config(1, heads, 256, 64, replay=False, arch=arch) == eager
    assert tuning.mamba2_prefill_state_config(1, 32, 256, 64, 48, arch=arch) == (
        32, 1, dict(BV=64, num_warps=8, num_stages=2),
    )
    assert tuning.mamba2_prefill_state_config(1, 16, 256, 64, 47, arch=arch) == (
        32, 1, dict(BV=32, num_warps=8, num_stages=2),
    )
    assert tuning.mamba2_prefill_state_config(1, 16, 256, 64, 48, arch=arch) == (
        64, 1, dict(BV=32, num_warps=4, num_stages=3),
    )
    assert tuning.mamba2_prefill_state_config(1, 16, 256, 128, 16, arch=arch) == (
        32, 1, dict(BV=32, num_warps=4, num_stages=2),
    )
    assert tuning.mamba2_prefill_state_config(4, 16, 256, 128, 16, arch=arch) == (
        64, 1, dict(BV=64, num_warps=4, num_stages=3),
    )
    assert tuning.mamba2_prefill_state_config(4, 32, 256, 128, 16, arch=arch) == (
        64, 1, dict(BV=64, num_warps=8, num_stages=3),
    )
    assert tuning.mamba2_prefill_state_config(16, 64, 256, 128, 16, arch=arch) == (
        64, 2, dict(BV=32, num_warps=2, num_stages=2),
    )
    assert tuning.mamba2_prefill_output_config(32, 127, arch=arch) == dict(BK=32, BV=64, num_warps=1, num_stages=3)
    assert tuning.mamba2_prefill_output_config(32, 128, arch=arch) == dict(BK=32, BV=64, num_warps=2, num_stages=4)
    assert tuning.mamba2_prefill_output_config(16, 1, head_dim=128, arch=arch) == dict(
        BK=32, BV=32, num_warps=1, num_stages=3,
    )
    assert tuning.mamba2_prefill_output_config(16, 64, head_dim=128, arch=arch) == dict(
        BK=32, BV=128, num_warps=1, num_stages=3,
    )
    assert tuning.mamba2_prefill_output_config(64, 128, head_dim=128, arch=arch) == dict(
        BK=64, BV=128, num_warps=4, num_stages=3,
    )
    assert tuning.construction_config("gdn", arch=arch) == (64, 64, 4, 8)
    assert tuning.construction_config("mamba2", tasks=4, segments=4, arch=arch) == (32, 64, 2, 8)
    assert tuning.construction_config("mamba2", tasks=4, segments=32, arch=arch) == (64, 32, 2, 8)


@pytest.mark.parametrize("arch", [90, 120])
def test_sm90_tuned_launch_parameters(arch):
    # GDN decode (FP32 & BF16)
    assert tuning.gdn_fp32_decode_config(1, arch=arch) == (64, 16, 1, 4)
    assert tuning.gdn_fp32_decode_config(8, arch=arch) == (32, 32, 2, 4)
    assert tuning.gdn_fp32_decode_config(16, arch=arch) == (64, 32, 1, 2)
    assert tuning.gdn_fp32_decode_config(64, arch=arch) == (32, 64, 2, 3)
    assert tuning.decode_config(1, arch=arch) == (128, 16, 1, 1)
    assert tuning.decode_config(8, arch=arch) == (64, 64, 2, 1)
    assert tuning.decode_config(32, arch=arch) == (64, 64, 2, 3)
    assert tuning.decode_config(64, arch=arch) == (64, 64, 1, 2)
    # GDN prefill & restore
    assert tuning.prefill_config("output", 3, arch=arch) == dict(BK=64, BV=64, num_warps=4, num_stages=4)
    assert tuning.prefill_config("output", 16, arch=arch) == dict(BK=32, BV=64, num_warps=2, num_stages=3)
    assert tuning.prefill_config("wy", 16, arch=arch) == dict(num_warps=2, num_stages=4)
    assert tuning.prefill_state_config(1, 16, fp32_gdn=True, chunks=8, arch=arch) == dict(BV=32, num_warps=4, num_stages=2)
    assert tuning.prefill_state_config(4, 32, fp32_gdn=True, chunks=16, arch=arch) == dict(BV=32, num_warps=2, num_stages=2)
    assert tuning.prefill_state_config(16, 16, fp32_gdn=True, chunks=128, arch=arch) == dict(BV=64, num_warps=4, num_stages=2)
    assert tuning.construction_config("gdn", tasks=8, segments=64, arch=arch) == (64, 64, 2, 4)
    # Mamba-2 decode shared across small (3B: 32H) and large (34B: 16H) models, plus safe tile clamping
    assert tuning.mamba2_decode_config(1, 16, 256, 128, replay=True, arch=arch) == (128, 16, 4, 1)
    assert tuning.mamba2_decode_config(32, 16, 256, 128, replay=True, arch=arch) == (32, 64, 2, 1)
    assert tuning.mamba2_decode_config(16, 32, 256, 128, replay=True, arch=arch) == (32, 64, 2, 1)
    assert tuning.mamba2_decode_config(64, 16, 256, 128, replay=True, arch=arch) == (32, 64, 2, 4)
    assert tuning.mamba2_decode_config(1, 16, 64, 32, replay=True, arch=arch) == (64, 16, 4, 1)
    # Mamba-2 prefill & restore
    assert tuning.mamba2_prefill_state_config(1, 16, 256, 128, 16, chunks=8, arch=arch) == (
        32, 1, dict(BV=32, num_warps=8, num_stages=2),
    )
    assert tuning.mamba2_prefill_state_config(4, 16, 256, 128, 16, chunks=16, arch=arch) == (
        64, 1, dict(BV=64, num_warps=8, num_stages=2),
    )
    assert tuning.mamba2_prefill_state_config(16, 16, 256, 128, 16, chunks=128, arch=arch) == (
        64, 1, dict(BV=64, num_warps=4, num_stages=2),
    )
    assert tuning.mamba2_prefill_state_config(16, 64, 256, 128, 16, chunks=128, arch=arch) == (
        64, 1, dict(BV=64, num_warps=8, num_stages=3),
    )
    assert tuning.mamba2_prefill_output_config(16, 64, state_dim=256, head_dim=128, arch=arch) == dict(
        BK=32, BV=128, num_warps=1, num_stages=2,
    )
    assert tuning.mamba2_prefill_output_config(16, 64, state_dim=256, head_dim=64, arch=arch) == dict(
        BK=32, BV=64, num_warps=1, num_stages=2,
    )
    assert tuning.mamba2_prefill_output_config(64, 128, state_dim=256, head_dim=128, arch=arch) == dict(
        BK=32, BV=64, num_warps=2, num_stages=3,
    )
    assert tuning.construction_config("mamba2", tasks=4, segments=4, arch=arch) == (64, 64, 8, 8)
    assert tuning.construction_config("mamba2", tasks=4, segments=32, arch=arch) == (64, 64, 2, 8)


def test_sm90_tuning_tables_override_only_the_target_arch(monkeypatch):
    prefill_key = (4, 16, 16, 16, 256, 128)
    decode_config = (64, 16, 2, 1)
    construct = (32, 64, 2, 8)
    monkeypatch.setattr(tuning, "_MAMBA2_SM90_DECODE", {(True, 256, 128): ((129, decode_config),)})
    monkeypatch.setattr(tuning, "_MAMBA2_SM90_PREFILL_STATE", {prefill_key: (32, 1, 64, 4, 3)})
    monkeypatch.setattr(tuning, "_MAMBA2_SM90_PREFILL_OUTPUT", {prefill_key: (64, 32, 2, 2)})
    monkeypatch.setattr(tuning, "_MAMBA2_SM90_RESTORE", {
        (72, 16, 256, 128, 4, 32): construct,
        (72, 16, 256, 128, 8, 48): (*construct[:3], 4),
        (36, 16, 256, 128, 4, 32): (32, 32, 2, 8),
    })
    for arch, tuned in ((80, False), (90, True), (120, True)):
        assert (tuning.mamba2_decode_config(8, 16, 256, 128, replay=True, arch=arch) == decode_config) is tuned
        assert (tuning.mamba2_prefill_state_config(4, 16, 256, 128, 16, chunks=16, arch=arch)[0] == 32) is tuned
        assert (tuning.mamba2_prefill_output_config(
            16, 16, requests=4, heads=16, state_dim=256, head_dim=128, arch=arch
        )["BK"] == 64) is tuned
        assert (tuning.construction_config(
            "mamba2", layers=72, heads=16, state_dim=256, head_dim=128, tasks=4, segments=32, arch=arch
        ) == construct) is tuned
        assert tuning.construction_tiles(
            "mamba2", layers=72, heads=16, state_dim=256, head_dim=128, arch=arch
        ) == (
            {(64, 64, 2), (64, 64, 8), (32, 64, 2)} if tuned else {(64, 32, 2), (32, 64, 2)}
        )


def test_sweep_output_uses_dispatch_schema(monkeypatch):
    from benchmarks.sweep_mamba2_sm90 import render_tables

    results = [
        {"stage": "replay", "key": (True, 256, 128, 32), "trials": [
            {"config": (64, 32, 4, 1), "us": 9.0}, {"config": (32, 64, 2, 2), "us": 8.0},
        ]},
        {"stage": "replay", "key": (True, 256, 128, 64), "trials": [
            {"config": (64, 32, 4, 1), "us": 16.0}, {"config": (32, 64, 2, 2), "us": 18.0},
        ]},
    ]
    snippet = {}
    exec(render_tables(results), snippet)
    monkeypatch.setattr(tuning, "_MAMBA2_SM90_DECODE", snippet["_MAMBA2_SM90_DECODE"])
    assert tuning.mamba2_decode_config(2, 16, 256, 128, replay=True, arch=90) == (32, 64, 2, 2)
    assert tuning.mamba2_decode_config(4, 16, 256, 128, replay=True, arch=120) == (64, 32, 4, 1)


@pytest.mark.parametrize("recurrent_type", ["gdn", "mamba2"])
def test_restore_passes_launch_config_to_native_module(monkeypatch, recurrent_type):
    from logssms.kernel.linear_attention import logstate

    layout = SimpleNamespace(
        num_linear_layers=2, num_key_heads=1, num_value_heads=16, head_k_dim=128,
        head_v_dim=64, granularity=16, log_decay_bytes=2048,
    )
    pool = SimpleNamespace(
        page_size=16, layout=layout, recurrent_type=recurrent_type, device=torch.device("cpu"),
        dtype=torch.bfloat16, state_dtype=torch.float32, head_payload_bytes=32768,
        allocator=SimpleNamespace(decay_full_frames=0, slot=lambda _: SimpleNamespace(kind="work")),
        storage=torch.empty(0), payload_frame_table=torch.empty(0), decay_frame_table=torch.empty(0),
    )
    native = object()
    select = Mock(return_value=(32, 64, 2, 7))
    load = Mock(return_value=SimpleNamespace(restore=native))
    launch = Mock()
    monkeypatch.setattr(logstate, "construction_config", select)
    monkeypatch.setattr(logstate, "_load_construction_module", load)
    monkeypatch.setattr(logstate, "call_cuda_ffi", launch)
    logstate.restore_log_state_chains(pool, [(None, [(5, 0, 16)], 7), (1, [(8, 0, 16)], 9)])
    select.assert_called_once_with(
        recurrent_type, layers=2, heads=16, state_dim=128, head_dim=64, tasks=2, segments=2, device=pool.device,
    )
    load.assert_called_once_with(16, 128, 64, 16, False, 32, 64, 2)
    assert launch.call_args.args[0] is native
    assert launch.call_args.args[-1] == 7


@pytest.mark.parametrize("recurrent_type,arch,expected_tiles", [
    ("gdn", 80, {(64, 64, 4)}),
    ("gdn", 120, {(64, 64, 4), (64, 64, 2)}),
    ("mamba2", 80, {(64, 32, 2), (32, 64, 2), (64, 64, 4)}),
    ("mamba2", 120, {(64, 64, 2), (64, 64, 8), (64, 64, 4)}),
])
def test_construction_warmup_caches_runtime_modules(monkeypatch, recurrent_type, arch, expected_tiles):
    from logssms.kernel.linear_attention import logstate

    pool = SimpleNamespace(
        page_size=16, device=torch.device("cuda:0"), recurrent_type=recurrent_type,
        layout=SimpleNamespace(
            num_linear_layers=2, num_key_heads=1, num_value_heads=16, head_k_dim=256,
            head_v_dim=128, granularity=16, log_decay_bytes=2048,
        ),
        dtype=torch.bfloat16, state_dtype=torch.bfloat16, head_payload_bytes=65536,
        allocator=SimpleNamespace(decay_full_frames=1, slot=lambda _: SimpleNamespace(kind="work")),
        storage=None, payload_frame_table=None, decay_frame_table=None,
    )
    compile_module = Mock(return_value=SimpleNamespace(restore=object(), copy=object()))
    launch = Mock()
    monkeypatch.setattr(tuning, "_cuda_arch", lambda _: arch)
    monkeypatch.setattr(logstate, "load_jit", compile_module)
    monkeypatch.setattr(logstate, "call_cuda_ffi", launch)
    monkeypatch.setattr(logstate, "make_device_vectors", lambda vectors, device: vectors)
    logstate._load_construction_module.cache_clear()
    try:
        logstate.warmup_construction(pool)
        assert compile_module.call_count == len(expected_tiles)
        assert {tuple(map(int, call.args[-3:])) for call in compile_module.call_args_list} == expected_tiles
        assert all(
            call.args[:6] == ("logstate_construction", "16", "256", "128", "16", "true")
            for call in compile_module.call_args_list
        )
        launch.assert_not_called()

        logstate.restore_log_state_chains(pool, [(None, [(5, 0, 16)], 7)])
        logstate.restore_log_state_chains(pool, [(None, [(5, 0, 16), (6, 0, 16)], 7)])
        logstate.copy_states(pool, [7], [9])
        assert launch.call_count == 3
        assert compile_module.call_count == len(expected_tiles)
    finally:
        logstate._load_construction_module.cache_clear()


def test_conv_decode_cpu_interpreter():
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], check=True,
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
    )


def _run_conv_decode_cases():
    import triton
    import torch.nn.functional as F
    from logssms.kernel.linear_attention.conv_decode import _conv_decode_kernel

    channels, batch, granularity = 6, 4, 16
    for width in (4, 5):
        state_len = width - 1
        for frame_elems, conv_frames in ((32, 1), (16, 2)):
            for token_offsets in (False, True):
                work = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
                reads = torch.tensor([1, 5, 3, 4], dtype=torch.int32)
                read_granules = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
                writes = torch.tensor([5, 6, 7, -1], dtype=torch.int32)
                granules = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
                offsets = torch.tensor([0, 31, 15, 15], dtype=torch.int32) if token_offsets else granules
                table = torch.arange(8 * 2 * conv_frames, dtype=torch.int32).reshape(8, 2, conv_frames)
                storage = torch.arange(table.numel() * frame_elems, dtype=torch.float32).reshape(-1, frame_elems) / 1000

                def snapshot(slot, granule):
                    return storage[table[slot, granule].long()].flatten()[:channels * state_len].reshape(channels, state_len)

                histories = torch.stack([snapshot(slot, g) for slot, g in zip(reads, read_granules)])
                previous = torch.stack([snapshot(slot, g) for slot, g in zip(writes[:3], granules)])
                x = torch.arange(batch * channels, dtype=torch.float32).reshape(batch, channels) / 10
                w = torch.arange(channels * width, dtype=torch.float32).reshape(channels, width) / 100
                bias = torch.arange(channels, dtype=torch.float32) / 10
                scaled = x * torch.tensor([.5, .5, .7, .7, .9, .9])
                window = torch.cat((histories, scaled[..., None]), dim=-1)
                expected_output = F.silu((window * w).sum(-1) + bias)
                expected_log = window[:3, :, 1:].clone()
                if token_offsets:
                    expected_log[0] = previous[0]
                _conv_decode_kernel[(batch, 1)](
                    x, w, bias, x, x, x, storage, storage.view(torch.uint8), table,
                    reads, read_granules, writes, offsets, work,
                    channels, 0, state_len, channels, 1, 0, 0, 0,
                    1, 1, frame_elems, 2, conv_frames, True, False, True, True, True, 8,
                    triton.next_power_of_2(width), 2, 4, .5, .7, .9, granularity if token_offsets else 1,
                )
                torch.testing.assert_close(x, expected_output)
                torch.testing.assert_close(torch.stack([snapshot(slot, 0) for slot in work]), window[:, :, 1:])
                torch.testing.assert_close(
                    torch.stack([snapshot(slot, g) for slot, g in zip(writes[:3], granules)]), expected_log,
                )


if __name__ == "__main__":
    _run_conv_decode_cases()
