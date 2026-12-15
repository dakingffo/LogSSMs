# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024, Tri Dao, Albert Gu.
# Adapted from mamba_ssm's selective state update for packed X/B/C and slotted state.

import triton
import triton.language as tl

from logssms.cache.logstate.layout import LOG_STATE_REPLAY_WINDOW
from ....layout import decay_pointer, log_pointer, slotted_state_offset, state_pointer, state_tile_pointer
from ....tuning import mamba2_decode_config


@triton.jit(
    do_not_specialize=["LAYER"],
    do_not_specialize_on_alignment=[
        "ReadSlots", "WriteSlots", "Payload", "DecayFrames", "LogSlots", "Positions",
    ],
)
def _selective_state_update_kernel(
    XBC, DT, A, BIAS, D, State, Storage, Payload, DecayFrames,
    ReadSlots, WriteSlots, LogSlots, Positions, Out,
    H: tl.constexpr, G: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    X_STRIDE: tl.constexpr, DT_ROW_STRIDE: tl.constexpr, DT_HEAD_STRIDE: tl.constexpr,
    READ_STRIDE: tl.constexpr, WRITE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr, LAYER_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
    LAYERS: tl.constexpr, LAYER,
    FRAME_BYTES: tl.constexpr, PAYLOAD_FRAMES: tl.constexpr, HEAD_BYTES: tl.constexpr,
    DECAY_BYTES: tl.constexpr, PAGE: tl.constexpr, GRANULARITY: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr, DT_SCALE: tl.constexpr,
    DIRECT_STORE: tl.constexpr = False,
    SLOTTED_STORE: tl.constexpr = True,
):
    value_tile = tl.program_id(0)
    request_head = tl.program_id(1)
    req, head = request_head // H, request_head % H
    group = head // (H // G)
    v = value_tile * BV + tl.arange(0, BV)
    out_ptr = Out + request_head * V + v

    if SLOTTED_STORE:
        write = tl.load(WriteSlots + req * WRITE_STRIDE)
        if write < 0:
            tl.store(out_ptr, 0., v < V)
            return
        read = tl.load(ReadSlots + req * READ_STRIDE)
        src = State + slotted_state_offset(read, LAYER, SLOT_STRIDE, LAYER_STRIDE) + head * HEAD_STRIDE
        dst = State + slotted_state_offset(write, LAYER, SLOT_STRIDE, LAYER_STRIDE) + head * HEAD_STRIDE
    else:
        read = tl.load(ReadSlots + req)
        payload = Storage.to(tl.pointer_type(XBC.dtype.element_ty))
        state_head = state_pointer(
            State, Payload, read, LAYER, head, 0,
            H, HEAD_BYTES, FRAME_BYTES, PAYLOAD_FRAMES,
        )

    row = XBC + req * X_STRIDE
    b_ptr = row + H * V + group * K
    c_ptr = b_ptr + G * K
    x = tl.load(row + head * V + v, v < V, other=0).to(tl.float32)
    dt = tl.load(DT + req * DT_ROW_STRIDE + head * DT_HEAD_STRIDE)
    if DT_SCALE != 1.:
        dt = (dt.to(tl.float32) * DT_SCALE).to(dt.dtype)
    dt = dt.to(tl.float32) + tl.load(BIAS + head).to(tl.float32)
    dt = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))
    log_decay = -tl.exp(tl.load(A + head).to(tl.float32)) * dt
    dA = tl.exp(log_decay)
    dx = dt * x

    y = tl.full((BV,), 0., tl.float32)
    for ki in range(triton.cdiv(K, BK)):
        k = ki * BK + tl.arange(0, BK)
        mask = (k[:, None] < K) & (v[None, :] < V)
        if SLOTTED_STORE:
            offsets = k[:, None] * V + v[None, :]
            state = tl.load(src + offsets, mask & (read >= 0), other=0.).to(tl.float32)
        else:
            tile = state_tile_pointer(
                State, Payload, state_head, read, LAYER, head, k, v,
                H, HEAD_BYTES, FRAME_BYTES, PAYLOAD_FRAMES, V,
            )
            state = tl.load(tile, mask, other=0.).to(tl.float32)
        b = tl.load(b_ptr + k, k < K, other=0.).to(tl.float32)
        c = tl.load(c_ptr + k, k < K, other=0.).to(tl.float32)
        state = state * dA + b[:, None] * dx[None, :]
        if SLOTTED_STORE:
            tl.store(dst + offsets, state, mask)
        else:
            tl.store(tile, state.to(state_head.dtype.element_ty), mask)
        y += tl.sum(state * c[:, None], axis=0)

    y += x * tl.load(D + head).to(tl.float32)
    tl.store(out_ptr, y, v < V)

    if DIRECT_STORE:
        log_slot = tl.load(LogSlots + req)
        position = tl.load(Positions + req)
        if value_tile == 0:
            if head % (H // G) == 0:
                columns = tl.arange(0, triton.next_power_of_2(K))
                key = tl.load(b_ptr + columns, columns < K, other=0)
                tl.store(log_pointer(
                    payload, Payload, log_slot, LAYER, head, position, columns,
                    LAYERS, H, K, V, GRANULARITY, PAGE, HEAD_BYTES, FRAME_BYTES, PAYLOAD_FRAMES, False, G,
                ), key, columns < K)
            tl.store(decay_pointer(
                Storage, DecayFrames, log_slot, (LAYER * PAGE + position) * H + head,
                True, FRAME_BYTES, DECAY_BYTES,
            ), log_decay)
        tl.store(log_pointer(
            payload, Payload, log_slot, LAYER, head, position, v,
            LAYERS, H, K, V, GRANULARITY, PAGE, HEAD_BYTES, FRAME_BYTES, PAYLOAD_FRAMES, True, G,
        ), dx, v < V)


def mamba2_decode_to_logstate(
    xbc, dt, A_log, dt_bias, D, config, pool, work_slots, log_slots, token_offsets,
    replay_counts, *, eager=False, out=None,
):
    output = xbc.new_empty((len(xbc), config.num_heads, config.head_dim)) if out is None else out
    bk, bv, warps, stages = mamba2_decode_config(
        len(xbc), config.num_heads, config.state_dim, config.head_dim, replay=not eager, device=xbc.device,
    )
    bk = min(bk, triton.next_power_of_2(config.state_dim))
    bv = min(bv, triton.next_power_of_2(config.head_dim))
    grid = (triton.cdiv(config.head_dim, bv), len(xbc) * config.num_heads)
    if not eager:
        from .replay import _mamba2_replay_kernel

        _mamba2_replay_kernel[grid](
            xbc, dt, A_log, dt_bias, D, pool.storage.view(pool.state_dtype), pool.storage,
            pool.payload_frame_table, pool.decay_frame_table,
            work_slots, log_slots, token_offsets, replay_counts, output,
            config.num_heads, config.num_groups, config.state_dim, config.head_dim,
            xbc.stride(0), dt.stride(0), dt.stride(1),
            pool.layout.num_linear_layers, config.layer_idx,
            pool.frame_bytes, pool.payload_frame_table.shape[1], pool.head_payload_bytes,
            pool.layout.log_decay_bytes, pool.page_size, LOG_STATE_REPLAY_WINDOW,
            bk, bv, num_warps=warps, num_stages=stages,
            GRANULARITY=pool.layout.granularity, DT_SCALE=config.dt_scale,
        )
        return output
    _selective_state_update_kernel[grid](
        xbc, dt, A_log, dt_bias, D, pool.storage.view(pool.state_dtype), pool.storage,
        pool.payload_frame_table, pool.decay_frame_table,
        work_slots, None, log_slots, token_offsets, output,
        config.num_heads, config.num_groups, config.state_dim, config.head_dim,
        xbc.stride(0), dt.stride(0), dt.stride(1),
        0, 0, 0, 0, 0,
        pool.layout.num_linear_layers, config.layer_idx,
        pool.frame_bytes, pool.payload_frame_table.shape[1], pool.head_payload_bytes,
        pool.layout.log_decay_bytes, pool.page_size, pool.layout.granularity,
        bk, bv, config.dt_scale,
        DIRECT_STORE=True, SLOTTED_STORE=False,
        num_warps=warps, num_stages=stages,
    )
    return output


def mamba2_decode_to_slots(
    xbc, dt, A_log, dt_bias, D, config, state, read_slots, write_slots, *, out=None,
):
    output = xbc.new_empty((len(xbc), config.num_heads, config.head_dim)) if out is None else out
    bk, bv, warps, stages = mamba2_decode_config(
        len(xbc), config.num_heads, config.state_dim, config.head_dim, replay=False, device=xbc.device,
    )
    bk = min(bk, triton.next_power_of_2(config.state_dim))
    bv = min(bv, triton.next_power_of_2(config.head_dim))
    _selective_state_update_kernel[(triton.cdiv(config.head_dim, bv), len(xbc) * config.num_heads)](
        xbc, dt, A_log, dt_bias, D, state, None, None, None,
        read_slots, write_slots, None, None, output,
        config.num_heads, config.num_groups, config.state_dim, config.head_dim,
        xbc.stride(0), dt.stride(0), dt.stride(1), read_slots.stride(0), write_slots.stride(0),
        state.stride(0), state.stride(1), state.stride(2),
        0, config.layer_idx,
        0, 0, 0, 0, 0, 0,
        bk, bv, config.dt_scale,
        DIRECT_STORE=False, SLOTTED_STORE=True,
        num_warps=warps, num_stages=stages,
    )
    return output
