from types import SimpleNamespace

import pytest
import torch

from logssms.kernel.linear_attention.vendor.fla.mamba2 import (
    mamba2_decode_to_logstate,
    mamba2_decode_to_slots,
)
from logssms.layers.mamba2 import Mamba2Config


@pytest.mark.parametrize("batch_size", [1, 8, 16, 32, 64])
@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("state_dim,head_dim", [(256, 64), (256, 128)])
def test_mamba2_decode_selects_launch_config(monkeypatch, batch_size, eager, state_dim, head_dim):
    from logssms.kernel.linear_attention.vendor.fla.mamba2 import replay, selective_state_update

    launches = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((self.name, grid, args, kwargs))
            return launch

    monkeypatch.setattr(selective_state_update, "_selective_state_update_kernel", Kernel("selective"))
    monkeypatch.setattr(replay, "_mamba2_replay_kernel", Kernel("replay"))

    config = Mamba2Config(4, 1, head_dim, state_dim, 3, 0)
    xbc = torch.empty(batch_size, config.conv_dim, dtype=torch.bfloat16)
    dt = torch.empty(batch_size, config.num_heads, dtype=torch.bfloat16)
    A = torch.empty(config.num_heads, dtype=torch.float32)
    bias = torch.empty(config.num_heads, dtype=torch.bfloat16)
    D = torch.empty(config.num_heads, dtype=torch.float32)
    slots = torch.zeros(batch_size, dtype=torch.int32)
    pool = SimpleNamespace(
        layout=SimpleNamespace(num_linear_layers=1, log_decay_bytes=1024, granularity=16),
        frame_bytes=32768,
        head_payload_bytes=32768,
        page_size=64,
        state_dtype=torch.bfloat16,
        storage=torch.empty(0, dtype=torch.uint8),
        payload_frame_table=torch.zeros(1, 6, dtype=torch.int32),
        decay_frame_table=slots,
    )

    mamba2_decode_to_logstate(
        xbc, dt, A, bias, D, config, pool, slots, slots, slots, slots, eager=eager,
    )
    name, grid, args, kwargs = launches.pop()
    if eager:
        assert name == "selective"
        assert kwargs["DIRECT_STORE"] is True
        assert kwargs["SLOTTED_STORE"] is False

        state = torch.empty(2, 1, config.num_heads, state_dim, head_dim, dtype=torch.bfloat16)
        mamba2_decode_to_slots(xbc, dt, A, bias, D, config, state, slots, slots)
        slot_name, slot_grid, slot_args, slot_kwargs = launches.pop()
        assert slot_name == "selective"
        assert slot_kwargs["DIRECT_STORE"] is False
        assert slot_kwargs["SLOTTED_STORE"] is True
        assert grid == slot_grid
        assert kwargs["num_warps"] == slot_kwargs["num_warps"]
        assert kwargs["num_stages"] == slot_kwargs["num_stages"]
        assert args[-3:-1] == slot_args[-3:-1]  # identical (bk, bv)
    else:
        assert name == "replay"
