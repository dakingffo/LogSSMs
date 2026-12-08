from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from logssms.cache.logstate.frame_pool import MHALogStatePool
from logssms.kernel.linear_attention.conv_decode import (
    _frame_element_offset,
    conv_decode,
)
from logssms.kernel.linear_attention.layout import slotted_state_offset
from logssms.layers.gated_delta import GatedDeltaConfig


@triton.jit
def _large_frame_offset_kernel(frame, result):
    value = tl.load(frame)
    tl.store(result, _frame_element_offset(value, 1 << 20))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_logstate_decode_conv_uses_64_bit_frame_offsets():
    frame = torch.tensor([2048], device="cuda", dtype=torch.int32)
    result = torch.empty(1, device="cuda", dtype=torch.int64)
    _large_frame_offset_kernel[(1,)](frame, result)
    assert result.item() == 1 << 31


@triton.jit(do_not_specialize=["layer"])
def _large_slotted_offset_kernel(slots, result, layer, layer_stride: tl.constexpr):
    row = tl.program_id(0)
    offset = slotted_state_offset(tl.load(slots + row), layer, 131072, layer_stride)
    tl.store(result + row, offset)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_marconi_state_offsets_support_large_layer_stride():
    slots = torch.tensor([0, 11333, 11337], device="cuda", dtype=torch.int32)
    result = torch.empty_like(slots, dtype=torch.int64)
    layer_stride = 1487011840
    for layer in (0, 12, 13, 15):
        _large_slotted_offset_kernel[(len(slots),)](slots, result, layer, layer_stride)
        assert result.tolist() == [
            slot * 131072 + layer * layer_stride for slot in (0, 11333, 11337)
        ]


def _config() -> GatedDeltaConfig:
    return GatedDeltaConfig(
        num_k_heads=2, num_v_heads=2, head_k_dim=32, head_v_dim=32,
        conv_dim=192, state_len=3, layer_idx=1,
    )


def _reference(x, weight, history):
    return F.silu(F.conv1d(
        torch.cat([history, x.unsqueeze(-1)], dim=-1),
        weight, groups=x.shape[-1],
    )).squeeze(-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("read_slots,write_slots", [([0, 2], [0, 2]), ([0, 2], [1, 2])])
@pytest.mark.parametrize("fused_input", [False, True])
@pytest.mark.parametrize("width", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_standard_decode_conv_matches_reference(read_slots, write_slots, fused_input, width, dtype):
    torch.manual_seed(93)
    config = replace(_config(), state_len=width - 1)
    x = torch.randn(2, config.conv_dim, device="cuda", dtype=dtype)
    if fused_input:
        projected = torch.randn(2, config.conv_dim + config.value_dim, device="cuda", dtype=x.dtype)
        projected[:, :config.conv_dim].copy_(x)
        x = projected[:, :config.conv_dim]
    weight = torch.randn(config.conv_dim, 1, width, device="cuda", dtype=x.dtype) * 0.1
    state = torch.randn(3, 2, config.conv_dim, width - 1, device="cuda", dtype=x.dtype)
    before = state.clone()
    reads = torch.tensor(read_slots, device="cuda", dtype=torch.int64)
    writes = torch.tensor(write_slots, device="cuda", dtype=torch.int64)
    expected = _reference(x, weight, before[reads, 1])
    q, k, v = conv_decode(
        x, weight, config, read_slots=reads, write_slots=writes,
        split_qkv=True, standard_state=state,
    )
    actual = torch.cat([q.flatten(2), k.flatten(2), v.flatten(2)], dim=-1)[:, 0]
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    for row, slot in enumerate(write_slots):
        expected_state = torch.cat([before[read_slots[row], 1, :, 1:], x[row, :, None]], -1)
        torch.testing.assert_close(state[slot, 1], expected_state, rtol=0, atol=0)
    torch.testing.assert_close(state[:, 0], before[:, 0], rtol=0, atol=0)
    for slot in set(range(3)) - set(write_slots):
        torch.testing.assert_close(state[slot], before[slot], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fused_input", [False, True])
@pytest.mark.parametrize("granularity", [16, 32, 64])
@pytest.mark.parametrize("read_log", [False, True])
@pytest.mark.parametrize("use_token_offsets", [False, True])
def test_logstate_decode_conv_writes_log_and_work_and_replays_graph(
    fused_input, granularity, read_log, use_token_offsets,
):
    config = _config()
    pool = MHALogStatePool(
        num_frames=64, page_size=64, granularity=granularity,
        num_attention_layers=1, num_kv_heads=1, head_dim=64,
        num_linear_layers=2, num_key_heads=2, num_value_heads=2,
        head_k_dim=32, head_v_dim=32, conv_dim=192, state_len=3,
        device=torch.device("cuda"), dtype=torch.bfloat16,
    )
    assert pool.reserve(logs=2, works=2) is not None
    slots = torch.tensor([2, 3], device="cuda", dtype=torch.int32)
    logs = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    zeros = torch.zeros(2, device="cuda", dtype=torch.int32)
    granules = torch.tensor([0, 64 // granularity - 1], device="cuda", dtype=torch.int32)
    read_slots = logs if read_log else slots
    read_granules = granules if read_log else zeros
    torch.manual_seed(94)
    x = torch.randn(2, 192, device="cuda", dtype=torch.bfloat16)
    if fused_input:
        projected = torch.randn(2, 256, device="cuda", dtype=x.dtype)
        projected[:, :192].copy_(x)
        x = projected[:, :192]
        output_gate = projected[:, 192:].clone()
    weight = torch.randn(192, 1, 4, device="cuda", dtype=x.dtype) * 0.1
    history = torch.randn(2, 192, 3, device="cuda", dtype=x.dtype)
    pool.write_conv(read_slots, read_granules, 1, history)
    write_positions = (
        {"write_token_offsets": granules * granularity + granularity - 1}
        if use_token_offsets else {"write_granules": granules}
    )

    def run():
        return conv_decode(
            x, weight, config, read_slots=read_slots, read_granules=read_granules,
            write_slots=logs, work_slots=slots, inplace=True, pool=pool, **write_positions,
        )

    expected = _reference(x, weight, history)
    shifted = torch.cat([history[:, :, 1:], x[:, :, None]], -1)
    actual = run()
    assert actual is x
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(pool.read_conv(logs, granules, 1), shifted, rtol=0, atol=0)
    torch.testing.assert_close(pool.read_conv(slots, zeros, 1), shifted, rtol=0, atol=0)
    if fused_input:
        torch.testing.assert_close(projected[:, 192:], output_gate, rtol=0, atol=0)

    # Use a changed input on replay to detect stale captured QKV or frame addresses.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = run()
    x.copy_(torch.randn_like(x))
    replay_granules = granules
    if use_token_offsets:
        replay_granules = granules.flip(0)
        offsets = replay_granules * granularity + torch.tensor([0, granularity - 1], device="cuda")
        write_positions["write_token_offsets"].copy_(offsets)
    expected_replay = _reference(x, weight, history)
    shifted = torch.cat([history[:, :, 1:], x[:, :, None]], -1)
    pool.write_conv(logs, replay_granules, 1, torch.full_like(history, 7))
    pool.write_conv(read_slots, read_granules, 1, history)
    expected_log = pool.read_conv(logs, replay_granules, 1)
    if use_token_offsets:
        expected_log[1:] = shifted[1:]
    else:
        expected_log = shifted
    graph.replay()
    torch.cuda.synchronize()
    assert graph_output is x
    torch.testing.assert_close(graph_output, expected_replay, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(pool.read_conv(logs, replay_granules, 1), expected_log, rtol=0, atol=0)
    torch.testing.assert_close(pool.read_conv(slots, zeros, 1), shifted, rtol=0, atol=0)
    if fused_input:
        torch.testing.assert_close(projected[:, 192:], output_gate, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_conv_reads_fused_qkv_views():
    from logssms.kernel.linear_attention.packed_conv import (
        packed_causal_conv1d,
    )

    torch.manual_seed(95)
    channels, state_len = 192, 3
    x = torch.randn(8, channels + 64, device="cuda", dtype=torch.bfloat16)[:, :channels]
    history = torch.randn(2, channels, state_len, device="cuda", dtype=x.dtype)
    weight = torch.randn(channels, 1, state_len + 1, device="cuda", dtype=x.dtype) * 0.1
    offsets = torch.tensor([0, 3, 8], device="cuda", dtype=torch.int32)
    chunks = torch.tensor([[0, 0], [1, 0]], device="cuda", dtype=torch.int32)
    actual = packed_causal_conv1d(x, weight, history, offsets, chunks)
    expected = torch.cat([
        F.silu(F.conv1d(
            torch.cat([history[i:i + 1], x[begin:end].T.unsqueeze(0)], dim=-1),
            weight, groups=channels,
        )).squeeze(0).T for i, (begin, end) in enumerate([(0, 3), (3, 8)])
    ])
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("decode", [False, True])
def test_partitioned_conv_scales_current_input_once(decode):
    from logssms.kernel.linear_attention.packed_conv import PackedConvStateIO, packed_causal_conv1d
    from logssms.layers.mamba2 import Mamba2Config

    torch.manual_seed(87)
    config = Mamba2Config(4, 1, 64, 128, 3, 0)
    scales, widths = (.7, .8, .9), (256, 128, 128)
    lengths = [1, 1] if decode else [7, 16]
    raw = torch.randn(sum(lengths), config.conv_dim + 32, device="cuda", dtype=torch.bfloat16)[:, :config.conv_dim]
    scaled = torch.cat([part * scale for part, scale in zip(raw.split(widths, -1), scales)], -1)
    history = torch.randn(2, config.conv_dim, 3, device="cuda", dtype=raw.dtype)
    weight = torch.randn(config.conv_dim, 1, 4, device="cuda", dtype=raw.dtype) * .2
    bias = torch.randn(config.conv_dim, device="cuda", dtype=raw.dtype) * .1
    storage = torch.empty(4, 1, config.conv_dim, 3, device="cuda", dtype=raw.dtype)
    storage[:2, 0].copy_(history)
    reads = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    writes = torch.tensor([2, 3], device="cuda", dtype=torch.int32)
    if decode:
        actual = conv_decode(raw, weight, config, bias=bias, round_conv=True,
                             read_slots=reads, write_slots=writes, standard_state=storage, inplace=True,
                             input_scales=scales, input_boundaries=config.conv_boundaries)
        assert actual is raw
    else:
        offsets = torch.tensor([0, 7, 23], device="cuda", dtype=torch.int32)
        chunks = torch.tensor([[0, 0], [1, 0]], device="cuda", dtype=torch.int32)
        slots = torch.full((23,), -1, device="cuda", dtype=torch.int32)
        slots[6], slots[22] = 2, 3
        actual = packed_causal_conv1d(raw, weight, history, offsets, chunks, bias,
                                      state_io=PackedConvStateIO(storage, slots),
                                      input_scales=scales, input_boundaries=config.conv_boundaries)
    expected, snapshots, begin = [], [], 0
    for i, length in enumerate(lengths):
        source = torch.cat((history[i:i + 1], scaled[begin:begin + length].T[None]), -1)
        expected.append(F.silu(F.conv1d(source, weight, bias, groups=config.conv_dim))[0].T)
        snapshots.append(source[0, :, -3:])
        begin += length
    torch.testing.assert_close(actual, torch.cat(expected), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(storage[2:, 0], torch.stack(snapshots), rtol=0, atol=0)
