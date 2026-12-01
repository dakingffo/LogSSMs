from __future__ import annotations

import triton
import triton.language as tl

from logssms.cache.logstate.layout import LOG_STATE_REPLAY_WINDOW
from ....layout import log_pointer, state_pointer
from ....replay import reconstruct_tile
from ....tuning import decode_config


@triton.jit(
    do_not_specialize=['LAYER'],
    do_not_specialize_on_alignment=['Payload', 'DecayFrames', 'WorkSlots', 'LogSlots', 'Positions', 'Counts'],
)
def _mamba2_replay_kernel(
    XBC, DT, A, Bias, D, State, Storage, Payload, DecayFrames,
    WorkSlots, LogSlots, Positions, Counts, Output,
    H: tl.constexpr, G: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    X_ROW_STRIDE: tl.constexpr, DS0: tl.constexpr, DS1: tl.constexpr,
    LAYERS: tl.constexpr, LAYER, EAGER: tl.constexpr,
    FRAME_BYTES: tl.constexpr, PAYLOAD_FRAMES: tl.constexpr, HEAD_BYTES: tl.constexpr,
    DECAY_BYTES: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
    GRANULARITY: tl.constexpr = 64,
    DT_SCALE: tl.constexpr = 1.,
):
    value_tile = tl.program_id(0)
    req = tl.program_id(1) // H
    head = tl.program_id(1) % H
    group = head // (H // G)
    v = value_tile * BV + tl.arange(0, BV)
    read = tl.load(WorkSlots + req)
    payload = Storage.to(tl.pointer_type(XBC.dtype.element_ty))
    state_head = state_pointer(
        State, Payload, read, LAYER, head, 0,
        H, HEAD_BYTES, FRAME_BYTES, PAYLOAD_FRAMES,
    )
    log_slot = tl.load(LogSlots + req)
    decay_frame = tl.load(DecayFrames + log_slot * 2).to(tl.int64)
    decay_index = tl.load(DecayFrames + log_slot * 2 + 1).to(tl.int64)
    decay_head = (Storage + decay_frame * FRAME_BYTES + decay_index * DECAY_BYTES).to(tl.pointer_type(tl.float32))
    position = tl.load(Positions + req)

    if not EAGER:
        count = tl.load(Counts + req)
        t = tl.arange(0, WINDOW)
        previous = position - count + t
        valid = t < count
        key_rows = log_pointer(
            payload, Payload, log_slot, LAYER, head, previous, 0,
            LAYERS, H, K, V, GRANULARITY, PAGE, HEAD_BYTES, FRAME_BYTES, PAYLOAD_FRAMES,
            False, G, position - count, position,
        )
        value_rows = log_pointer(
            payload, Payload, log_slot, LAYER, head, previous, 0,
            LAYERS, H, K, V, GRANULARITY, PAGE, HEAD_BYTES, FRAME_BYTES, PAYLOAD_FRAMES,
            True, G, position - count, position,
        )
        decays = tl.load(decay_head + (LAYER * PAGE + previous) * H + head, valid, other=0)
        total = tl.sum(decays)
        total_decay = tl.exp(total)
        suffix = tl.exp(total - tl.cumsum(decays))
        values = tl.load(value_rows[:, None] + v[None, :],
                         valid[:, None] & (v[None, :] < V), other=0)
        scaled = (values.to(tl.float32) * suffix[:, None]).to(XBC.dtype.element_ty)

    dt = tl.load(DT + req * DS0 + head * DS1)
    if DT_SCALE != 1.:
        dt = (dt.to(tl.float32) * DT_SCALE).to(dt.dtype)
    dt = dt.to(tl.float32) + tl.load(Bias + head).to(tl.float32)
    dt = tl.where(dt > 20, dt, tl.log(1.0 + tl.exp(dt)))
    log_decay = -tl.exp(tl.load(A + head).to(tl.float32)) * dt
    decay = tl.exp(log_decay)
    x = tl.load(XBC + req * X_ROW_STRIDE + head * V + v, v < V, other=0).to(tl.float32)
    update = x * dt
    state_q = tl.zeros((BV,), tl.float32)
    kq = tl.full((), 0., tl.float32)
    key_head = XBC + req * X_ROW_STRIDE + H * V + group * K
    query_head = key_head + G * K
    for ki in range(tl.cdiv(K, BK)):
        k = ki * BK + tl.arange(0, BK)
        mask = (k[:, None] < K) & (v[None, :] < V)
        if not EAGER:
            state = reconstruct_tile(state_head, key_rows, scaled, valid, k, v, total_decay, K, V)
        else:
            state = tl.load(state_head + k[:, None] * V + v[None, :], mask, other=0).to(tl.float32)
        key = tl.load(key_head + k, k < K, other=0).to(tl.float32)
        query = tl.load(query_head + k, k < K, other=0).to(tl.float32)
        state_q += tl.sum(state * query[:, None], 0)
        kq += tl.sum(key * query)
        if EAGER:
            updated = state * decay + key[:, None] * update[None, :]
            tl.store(state_head + k[:, None] * V + v[None, :],
                     updated.to(state_head.dtype.element_ty), mask)

    y = decay * state_q + kq * update + x * tl.load(D + head).to(tl.float32)
    tl.store(Output + (req * H + head) * V + v, y, v < V)
    if value_tile == 0:
        if head % (H // G) == 0:
            columns = tl.arange(0, triton.next_power_of_2(K))
            key = tl.load(key_head + columns, columns < K, other=0)
            tl.store(log_pointer(
                payload, Payload, log_slot, LAYER, head, position, columns,
                LAYERS, H, K, V, GRANULARITY, PAGE, HEAD_BYTES, FRAME_BYTES, PAYLOAD_FRAMES, False, G,
            ), key, columns < K)
        tl.store(decay_head + (LAYER * PAGE + position) * H + head, log_decay)
    tl.store(log_pointer(
        payload, Payload, log_slot, LAYER, head, position, v,
        LAYERS, H, K, V, GRANULARITY, PAGE, HEAD_BYTES, FRAME_BYTES, PAYLOAD_FRAMES, True, G,
    ), update, v < V)
    if not EAGER:
        if (position + 1) % WINDOW == 0:
            for ki in range(tl.cdiv(K, BK)):
                k = ki * BK + tl.arange(0, BK)
                mask = (k[:, None] < K) & (v[None, :] < V)
                state = reconstruct_tile(state_head, key_rows, scaled, valid, k, v, total_decay, K, V)
                key = tl.load(key_head + k, k < K, other=0).to(tl.float32)
                updated = state * decay + key[:, None] * update[None, :]
                tl.store(state_head + k[:, None] * V + v[None, :], updated.to(state_head.dtype.element_ty), mask)


def mamba2_decode_to_logstate(
    xbc, dt, A_log, dt_bias, D, config, pool, work_slots, log_slots, token_offsets,
    replay_counts, *, eager=False, out=None,
):
    output = xbc.new_empty((len(xbc), config.num_heads, config.head_dim)) if out is None else out
    bk, bv, warps, stages = decode_config(len(xbc))
    bk = min(bk, triton.next_power_of_2(config.state_dim))
    bv = min(bv, triton.next_power_of_2(config.head_dim))
    _mamba2_replay_kernel[(triton.cdiv(config.head_dim, bv), len(xbc) * config.num_heads)](
        xbc, dt, A_log, dt_bias, D, pool.storage.view(pool.state_dtype), pool.storage,
        pool.payload_frame_table, pool.decay_frame_table,
        work_slots, log_slots, token_offsets, replay_counts, output,
        config.num_heads, config.num_groups, config.state_dim, config.head_dim,
        xbc.stride(0), dt.stride(0), dt.stride(1),
        pool.layout.num_linear_layers, config.layer_idx, eager,
        pool.frame_bytes, pool.payload_frame_table.shape[1], pool.head_payload_bytes,
        pool.layout.log_decay_bytes, pool.page_size, LOG_STATE_REPLAY_WINDOW,
        bk, bv, num_warps=warps, num_stages=stages,
        GRANULARITY=pool.layout.granularity, DT_SCALE=config.dt_scale,
    )
    return output
