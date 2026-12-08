# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024, Tri Dao, Albert Gu.
# Adapted from mamba_ssm's selective state update for packed X/B/C and slotted state.

import triton
import triton.language as tl

from ....layout import slotted_state_offset
from ....tuning import mamba2_decode_config


@triton.jit(
    do_not_specialize=["LAYER"],
    do_not_specialize_on_alignment=["ReadSlots", "WriteSlots"],
)
def _selective_state_update_kernel(
    XBC, DT, A, BIAS, D, State, ReadSlots, WriteSlots, Out,
    H: tl.constexpr, G: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    X_STRIDE: tl.constexpr, DT_ROW_STRIDE: tl.constexpr, DT_HEAD_STRIDE: tl.constexpr,
    READ_STRIDE: tl.constexpr, WRITE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr, LAYER_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
    LAYER, BK: tl.constexpr, BV: tl.constexpr, DT_SCALE: tl.constexpr,
):
    value_tile = tl.program_id(0)
    request_head = tl.program_id(1)
    req, head = request_head // H, request_head % H
    group = head // (H // G)
    v = value_tile * BV + tl.arange(0, BV)
    out_ptr = Out + request_head * V + v
    write = tl.load(WriteSlots + req * WRITE_STRIDE)
    if write < 0:
        tl.store(out_ptr, 0., v < V)
        return

    read = tl.load(ReadSlots + req * READ_STRIDE)
    src = State + slotted_state_offset(read, LAYER, SLOT_STRIDE, LAYER_STRIDE) + head * HEAD_STRIDE
    dst = State + slotted_state_offset(write, LAYER, SLOT_STRIDE, LAYER_STRIDE) + head * HEAD_STRIDE
    row = XBC + req * X_STRIDE
    b_ptr = row + H * V + group * K
    c_ptr = b_ptr + G * K
    x = tl.load(row + head * V + v, v < V, other=0).to(tl.float32)
    dt = tl.load(DT + req * DT_ROW_STRIDE + head * DT_HEAD_STRIDE)
    if DT_SCALE != 1.:
        dt = (dt.to(tl.float32) * DT_SCALE).to(dt.dtype)
    dt = dt.to(tl.float32) + tl.load(BIAS + head).to(tl.float32)
    dt = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))
    dA = tl.exp(-tl.exp(tl.load(A + head).to(tl.float32)) * dt)
    dx = dt * x

    y = tl.full((BV,), 0., tl.float32)
    for ki in range(triton.cdiv(K, BK)):
        k = ki * BK + tl.arange(0, BK)
        offsets = k[:, None] * V + v[None, :]
        mask = (k[:, None] < K) & (v[None, :] < V)
        state = tl.load(src + offsets, mask & (read >= 0), other=0.).to(tl.float32)
        b = tl.load(b_ptr + k, k < K, other=0.).to(tl.float32)
        c = tl.load(c_ptr + k, k < K, other=0.).to(tl.float32)
        state = state * dA + b[:, None] * dx[None, :]
        tl.store(dst + offsets, state, mask)
        y += tl.sum(state * c[:, None], axis=0)

    y += x * tl.load(D + head).to(tl.float32)
    tl.store(out_ptr, y, v < V)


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
        xbc, dt, A_log, dt_bias, D, state, read_slots, write_slots, output,
        config.num_heads, config.num_groups, config.state_dim, config.head_dim,
        xbc.stride(0), dt.stride(0), dt.stride(1), read_slots.stride(0), write_slots.stride(0),
        state.stride(0), state.stride(1), state.stride(2), config.layer_idx, bk, bv, config.dt_scale,
        num_warps=warps, num_stages=stages,
    )
    return output
