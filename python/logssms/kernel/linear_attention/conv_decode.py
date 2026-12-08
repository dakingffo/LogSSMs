# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao.
# Adapted from vLLM causal_conv1d.py at 2cc2e68d1c5652a5bc7ae10422697308e2193359.
# LogSSMs changes: indexed frame reads, separate state destinations, and Q/K/V stores.
# License: third_party/licenses/vllm-Apache-2.0.txt

import torch
import triton
import triton.language as tl

from .packed_conv import _scale_conv_input, _conv_input_scale_args
from .layout import conv_pointer, slotted_state_offset


@triton.jit
def _frame_element_offset(frame, frame_elems: tl.constexpr):
    return frame.to(tl.int64) * frame_elems


@triton.jit(
    do_not_specialize=['LAYER'],
    do_not_specialize_on_alignment=['FrameTable', 'ReadSlots', 'ReadGranules', 'WriteSlots', 'WriteGranules', 'WorkSlots'],
)
def _conv_decode_kernel(
    X, W, Bias, Q, K, V, StandardState, Storage, FrameTable,
    ReadSlots, ReadGranules, WriteSlots, WriteGranules, WorkSlots,
    C: tl.constexpr, KEY_DIM: tl.constexpr, STATE_LEN: tl.constexpr,
    X_ROW_STRIDE: tl.constexpr, X_COL_STRIDE: tl.constexpr,
    STATE_SLOT_STRIDE: tl.constexpr, STATE_LAYER_STRIDE: tl.constexpr, LAYER,
    READ_STRIDE: tl.constexpr, WRITE_STRIDE: tl.constexpr,
    FRAME_ELEMS: tl.constexpr, NUM_GRANULES: tl.constexpr, CONV_FRAMES: tl.constexpr,
    HAS_BIAS: tl.constexpr, SPLIT_QKV: tl.constexpr, INPLACE: tl.constexpr,
    ROUND_CONV: tl.constexpr,
    LOGSTATE: tl.constexpr, BLOCK_C: tl.constexpr,
    K_PAD: tl.constexpr,
    END0: tl.constexpr, END1: tl.constexpr,
    SCALE0: tl.constexpr, SCALE1: tl.constexpr, SCALE2: tl.constexpr,
    WRITE_GRANULE_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    ch = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)

    read_slot = tl.load(ReadSlots + b * READ_STRIDE)
    write_slot = tl.load(WriteSlots + b * WRITE_STRIDE)
    do_write_log = write_slot >= 0
    if LOGSTATE:
        read_granule = tl.load(ReadGranules + b)
        raw_offset = tl.load(WriteGranules + b)
        write_granule = raw_offset // WRITE_GRANULE_SIZE
        if WRITE_GRANULE_SIZE > 1:
            do_write_log = do_write_log & ((raw_offset + 1) % WRITE_GRANULE_SIZE == 0)
        work_slot = tl.load(WorkSlots + b)
        state_ptr = tl.cast(Storage, tl.pointer_type(X.dtype.element_ty))
        if CONV_FRAMES == 1:
            read_frame = tl.load(FrameTable + read_slot * NUM_GRANULES + read_granule,
                                 read_slot >= 0, other=0)
            old_base = _frame_element_offset(read_frame, FRAME_ELEMS) + LAYER * C * STATE_LEN
            if (read_slot == work_slot) & (read_granule == 0):
                work_base = old_base
            else:
                work_frame = tl.load(FrameTable + work_slot * NUM_GRANULES)
                work_base = _frame_element_offset(work_frame, FRAME_ELEMS) + LAYER * C * STATE_LEN
        else:
            old_base = 0
            work_base = 0
    else:
        state_ptr = StandardState
        old_base = slotted_state_offset(read_slot, LAYER, STATE_SLOT_STRIDE, STATE_LAYER_STRIDE)

    # Load each tap once. Each lane owns one channel, including both
    # destinations when the history is updated in place.
    active = ch < C
    history = ()
    element = LAYER * C * STATE_LEN + ch * STATE_LEN
    for tap in tl.static_range(STATE_LEN):
        if LOGSTATE and CONV_FRAMES > 1:
            src = conv_pointer(state_ptr, FrameTable, read_slot, read_granule, element + tap,
                               NUM_GRANULES, CONV_FRAMES, FRAME_ELEMS, active)
        else:
            src = state_ptr + old_base + ch * STATE_LEN + tap
        history += (tl.load(src, active & (read_slot >= 0), other=0),)
    x_ptr = X + b * X_ROW_STRIDE + ch * X_COL_STRIDE
    current = tl.load(x_ptr, active, other=0)
    history += (_scale_conv_input(current, ch, END0, END1, SCALE0, SCALE1, SCALE2),)

    taps = tl.arange(0, K_PAD)
    weights = tl.load(W + ch[:, None] * (STATE_LEN + 1) + taps[None, :],
                      active[:, None] & (taps[None, :] <= STATE_LEN), other=0)
    acc = tl.zeros((BLOCK_C,), tl.float32)
    for tap in tl.static_range(STATE_LEN + 1):
        weight = tl.gather(weights, tl.full((BLOCK_C, 1), tap, tl.int32), 1).reshape((BLOCK_C,))
        acc += history[tap] * weight
    if not LOGSTATE or do_write_log:
        if LOGSTATE and CONV_FRAMES == 1:
            write_frame = tl.load(FrameTable + write_slot * NUM_GRANULES + write_granule)
            new_base = _frame_element_offset(write_frame, FRAME_ELEMS) + LAYER * C * STATE_LEN
        elif not LOGSTATE:
            new_base = slotted_state_offset(write_slot, LAYER, STATE_SLOT_STRIDE, STATE_LAYER_STRIDE)
        for tap in tl.static_range(STATE_LEN):
            if LOGSTATE and CONV_FRAMES > 1:
                dst = conv_pointer(state_ptr, FrameTable, write_slot, write_granule, element + tap,
                                   NUM_GRANULES, CONV_FRAMES, FRAME_ELEMS, active)
            else:
                dst = state_ptr + new_base + ch * STATE_LEN + tap
            tl.store(dst, history[tap + 1], active if LOGSTATE else active & do_write_log)
    if LOGSTATE:
        for tap in tl.static_range(STATE_LEN):
            if CONV_FRAMES > 1:
                work = conv_pointer(state_ptr, FrameTable, work_slot, 0, element + tap,
                                    NUM_GRANULES, CONV_FRAMES, FRAME_ELEMS, active)
            else:
                work = state_ptr + work_base + ch * STATE_LEN + tap
            tl.store(work, history[tap + 1], active)
    if HAS_BIAS:
        acc += tl.load(Bias + ch, active, other=0).to(tl.float32)
    if ROUND_CONV:
        acc = acc.to(X.dtype.element_ty).to(tl.float32)
    acc = acc / (1 + tl.exp(-acc))
    if SPLIT_QKV:
        tl.store(Q + b * KEY_DIM + ch, acc, active & (ch < KEY_DIM))
        tl.store(K + b * KEY_DIM + ch - KEY_DIM, acc,
                 active & (ch >= KEY_DIM) & (ch < 2 * KEY_DIM))
        tl.store(V + b * (C - 2 * KEY_DIM) + ch - 2 * KEY_DIM, acc, active & (ch >= 2 * KEY_DIM))
    elif INPLACE:
        tl.store(x_ptr, acc, active)
    else:
        tl.store(Q + b * C + ch, acc, active)


def conv_decode(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    config,
    *,
    bias: torch.Tensor | None = None,
    split_qkv: bool = False,
    inplace: bool = False,
    round_conv: bool = False,
    read_slots: torch.Tensor,
    write_slots: torch.Tensor,
    standard_state: torch.Tensor | None = None,
    pool=None,
    read_granules: torch.Tensor | None = None,
    write_granules: torch.Tensor | None = None,
    write_token_offsets: torch.Tensor | None = None,
    work_slots: torch.Tensor | None = None,
    input_boundaries: tuple[int, int] | None = None,
    input_scales: tuple[float, float, float] = (1., 1., 1.),
):
    """Update the work history and write Log snapshots at token-offset boundaries.

    Explicit write_granules select an unconditional snapshot for each valid slot.
    """
    assert mixed_qkv.is_cuda and mixed_qkv.ndim == 2
    assert 1 <= config.state_len <= 5
    bs, channels = mixed_qkv.shape
    assert channels == config.conv_dim
    assert not inplace or (not split_qkv and mixed_qkv.stride(1) == 1)
    if split_qkv:
        q = torch.empty((bs, 1, config.num_k_heads, config.head_k_dim),
                        dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        k = torch.empty_like(q)
        v = torch.empty((bs, 1, config.num_v_heads, config.head_v_dim),
                        dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    else:
        q = mixed_qkv if inplace else torch.empty(
            (bs, channels), dtype=mixed_qkv.dtype, device=mixed_qkv.device,
        )
        k = v = q
    logstate = pool is not None
    write_granule_size = 1
    if logstate:
        assert read_granules is not None
        assert (write_granules is None) != (write_token_offsets is None)
        if write_token_offsets is not None:
            write_granules = write_token_offsets
            write_granule_size = pool.layout.granularity
        assert work_slots is not None
        state = pool.storage
        table = pool.conv_frame_table
        frame_elems = pool.frame_bytes // mixed_qkv.element_size()
        num_granules = pool.layout.num_granules
        slot_stride = layer_stride = 0
    else:
        assert standard_state is not None
        state = standard_state
        table = standard_state
        read_granules = write_granules = work_slots = read_slots
        frame_elems = num_granules = 1
        slot_stride, layer_stride = standard_state.stride()[:2]
    _conv_decode_kernel[(bs, triton.cdiv(channels, 256))](
        mixed_qkv, weight, bias, q, k, v, state, state, table,
        read_slots, read_granules, write_slots, write_granules, work_slots,
        channels, config.key_dim if split_qkv else 0, config.state_len,
        mixed_qkv.stride(0), mixed_qkv.stride(1),
        slot_stride, layer_stride, config.layer_idx,
        read_slots.stride(0), write_slots.stride(0), frame_elems, num_granules,
        pool.allocator.conv_frames if logstate else 1,
        bias is not None, split_qkv, inplace, round_conv, logstate, 256,
        triton.next_power_of_2(config.state_len + 1),
        *_conv_input_scale_args(channels, input_boundaries, input_scales),
        write_granule_size,
        num_warps=4,
    )
    return (q, k, v) if split_qkv else q
