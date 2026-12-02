# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024, Tri Dao, Albert Gu.
# SSD chunk-state construction and state passing adapted from mamba_ssm.
# Uses packed sequence boundaries and writes checkpoints through the cache descriptors.

from __future__ import annotations

import torch
import triton
import triton.language as tl

from triton.language.extra.cuda import libdevice

from ....state_io import (
    ChunkStateIO, ChunkLogIO, _chunk_state_pointer, _store_chunk_state_tile, _store_chunk_log,
)
from ....tuning import prefill_state_config
from ..chunk_o import chunk_fwd_o
from ..cumsum import chunk_local_cumsum


@triton.jit
def _mamba2_step(dt, bias, DT_SCALE: tl.constexpr):
    if DT_SCALE != 1.:
        dt = (dt.to(tl.float32) * DT_SCALE).to(dt.dtype)
    dt = dt.to(tl.float32) + bias.to(tl.float32)
    return tl.where(dt > 20, dt, libdevice.log1p(tl.exp(tl.minimum(dt, 20.))))


def _xbc_views(xbc, config):
    width = config.num_groups * config.state_dim
    x, b, c = xbc.split((config.value_dim, width, width), dim=-1)
    return (x.unflatten(-1, (config.num_heads, config.head_dim)),
            b.unflatten(-1, (config.num_groups, config.state_dim)),
            c.unflatten(-1, (config.num_groups, config.state_dim)))


@triton.jit(do_not_specialize=["ROWS", "DS0"])
def _mamba2_prepare_kernel(
    X, DT, A, Bias, Values, Decay, H: tl.constexpr, V: tl.constexpr,
    XS: tl.constexpr, DS0, DS1: tl.constexpr, ROWS,
    BR: tl.constexpr, BV: tl.constexpr, DT_SCALE: tl.constexpr,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    row, head = rows.to(tl.int64) // H, rows % H
    col = tl.arange(0, BV)
    active = rows < ROWS
    dt = _mamba2_step(tl.load(DT + row * DS0 + head * DS1, active, other=0),
                      tl.load(Bias + head), DT_SCALE)
    x = tl.load(X + (row * XS + head * V)[:, None] + col[None, :],
                active[:, None] & (col[None, :] < V), other=0)
    tl.store(Values + rows[:, None].to(tl.int64) * V + col[None, :],
             x.to(tl.float32) * dt[:, None], active[:, None] & (col[None, :] < V))
    tl.store(Decay + rows, -tl.exp(tl.load(A + head).to(tl.float32)) * dt, active)


def prepare_mamba2(xbc, dt, A_log, dt_bias, config):
    """Prepare explicit scaled values for callers of the decomposed SSD stages."""
    x, keys, queries = _xbc_views(xbc, config)
    values = xbc.new_empty(x.shape)
    decay = dt.new_empty(dt.shape, dtype=torch.float32)
    rows = dt.numel()
    if rows:
        _mamba2_prepare_kernel[(triton.cdiv(rows, 16),)](
            x, dt, A_log, dt_bias, values, decay, config.num_heads, config.head_dim,
            x.stride(0), dt.stride(0), dt.stride(1), rows, 16,
            triton.next_power_of_2(config.head_dim), config.dt_scale,
            num_warps=4, enable_fp_fusion=False,
        )
    return keys, queries, values, decay


@triton.jit(do_not_specialize_on_alignment=["Offsets", "Chunks"])
def _mamba2_chunk_dt_kernel(
    DT, Bias, A, Offsets, Chunks, Steps, Cumulative, Decay,
    H: tl.constexpr, DS0: tl.constexpr, DS1: tl.constexpr,
    BT: tl.constexpr, BH: tl.constexpr, DT_SCALE: tl.constexpr,
):
    chunk = tl.program_id(0)
    req = tl.load(Chunks + chunk * 2)
    local = tl.load(Chunks + chunk * 2 + 1)
    row = tl.load(Offsets + req) + local * BT + tl.arange(0, BT)
    head = tl.program_id(1) * BH + tl.arange(0, BH)
    mask = (row < tl.load(Offsets + req + 1))[:, None] & (head < H)[None, :]
    raw = tl.load(DT + row[:, None] * DS0 + head[None, :] * DS1, mask, other=0)
    step = _mamba2_step(raw, tl.load(Bias + head, head < H, other=0)[None, :], DT_SCALE)
    decay = -tl.exp(tl.load(A + head, head < H, other=0).to(tl.float32))[None, :] * step
    off = row[:, None] * H + head[None, :]
    tl.store(Steps + off, step, mask)
    tl.store(Cumulative + off, tl.cumsum(decay, axis=0) * 1.4426950216, mask)
    if Decay is not None:
        tl.store(Decay + off, decay, mask)


def mamba2_prefill_from_conv(xbc, dt, A_log, dt_bias, D, config, state_io, indices,
                            chunk_size, *, log_io=None, out=None):
    x, keys, queries = _xbc_views(xbc, config)
    steps = dt.new_empty(dt.shape, dtype=torch.float32)
    cumulative = torch.empty_like(steps)
    decay = torch.empty_like(steps) if log_io is not None else None
    _mamba2_chunk_dt_kernel[(len(indices.chunk_indices), triton.cdiv(config.num_heads, 8))](
        dt, dt_bias, A_log, indices.cu_seqlens, indices.chunk_indices,
        steps, cumulative, decay, config.num_heads, dt.stride(0), dt.stride(1),
        chunk_size, 8, config.dt_scale, num_warps=4, enable_fp_fusion=False,
    )
    return mamba2_prefill(
        xbc, keys, queries, x, decay, D, state_io, indices, chunk_size,
        log_io=log_io, out=out, steps=steps, cumulative_gate=cumulative.unsqueeze(0),
    )


@triton.jit(
    do_not_specialize=['LAYER'],
    do_not_specialize_on_alignment=[
        'Offsets', 'ChunkOffsets', 'Read', 'Writes', 'Final', 'Payload', 'LogSlots', 'Positions',
        'DecayFrames',
    ],
)
def _mamba2_prefill_state_kernel(
    Keys, Values, Steps, Decay, Storage, Offsets, ChunkOffsets,
    Hidden, Read, Writes, Final, Payload, LogSlots, Positions, DecayFrames, LogGate,
    H: tl.constexpr, G: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr, BT: tl.constexpr,
    KS: tl.constexpr, VS: tl.constexpr, K_TILES: tl.constexpr,
    SS: tl.constexpr, LS: tl.constexpr, HS: tl.constexpr, LAYER,
    LOGSTATE: tl.constexpr, FRAME_BYTES: tl.constexpr, FRAMES: tl.constexpr,
    HEAD_BYTES: tl.constexpr, LAYERS: tl.constexpr, GRANULARITY: tl.constexpr,
    PAGE: tl.constexpr, STORE_FINAL: tl.constexpr, STORE_LOG: tl.constexpr,
    DECAY_BYTES: tl.constexpr, KEY_HEADS: tl.constexpr,
):
    req = tl.program_id(1) // H
    head = tl.program_id(1) % H
    group = head // (H // G)
    v = tl.program_id(0) * BV + tl.arange(0, BV)
    read = tl.load(Read + req)
    states = ()
    for ki in tl.static_range(K_TILES):
        k = (tl.program_id(2) * K_TILES + ki) * BK + tl.arange(0, BK)
        initial = _chunk_state_pointer(
            Storage, Payload, read, head, k[:, None] * V + v[None, :],
            SS, LS, HS, LAYER, H, LOGSTATE, FRAME_BYTES, FRAMES, HEAD_BYTES,
            K, V, LAYERS, GRANULARITY, PAGE,
        )
        state = tl.load(initial, (k[:, None] < K) & (v[None, :] < V) & (read >= 0), other=0).to(tl.float32)
        states += (state,)
    begin = tl.load(Offsets + req).to(tl.int32)
    end = tl.load(Offsets + req + 1).to(tl.int32)
    chunk = tl.load(ChunkOffsets + req).to(tl.int32)
    t = tl.arange(0, BT)
    for start in range(begin, end, BT):
        row = start.to(tl.int64) + t
        active = row < end
        value = tl.load(Values + row[:, None] * VS + head * V + v[None, :],
                        active[:, None] & (v[None, :] < V), other=0).to(tl.float32)
        if Steps is not None:
            step = tl.load(Steps + row * H + head, active, other=0)
            value = (value * step[:, None]).to(Values.dtype.element_ty).to(tl.float32)
        if STORE_LOG:
            if tl.program_id(2) == 0:
                _store_chunk_log(
                    Storage, Payload, DecayFrames, LogSlots, Positions, LogGate, Keys,
                    value, row, active, head, v, tl.program_id(0),
                    K, V, G, H, LAYER, PAGE, FRAME_BYTES, FRAMES, HEAD_BYTES,
                    DECAY_BYTES, triton.next_power_of_2(K), LAYERS, GRANULARITY, KEY_HEADS, KS,
                )
        dA_cs = tl.load(Decay + row * H + head, active, other=0)
        dA_cs_last = tl.load(Decay + (tl.minimum(start + BT, end) - 1) * H + head)
        scale = tl.exp2(tl.minimum(dA_cs_last - dA_cs, 0.0))
        scaled_value = (value * scale[:, None]).to(Keys.dtype.element_ty)
        carry_scale = tl.exp2(dA_cs_last)
        slot = tl.load(Writes + chunk)
        next_states = ()
        for ki in tl.static_range(K_TILES):
            k = (tl.program_id(2) * K_TILES + ki) * BK + tl.arange(0, BK)
            state = states[ki]
            tl.store(Hidden + ((chunk.to(tl.int64) * H + head) * K + k[:, None]) * V + v[None, :],
                     state, (k[:, None] < K) & (v[None, :] < V))
            key = tl.load(Keys + row[None, :] * KS + group * K + k[:, None],
                          active[None, :] & (k[:, None] < K), other=0)
            contribution = tl.dot(key, scaled_value)
            state = carry_scale * state + contribution
            if slot >= 0:
                _store_chunk_state_tile(
                    Storage, Payload, state, slot, head, k, v, K, V, SS, LS, HS,
                    LAYER, H, LOGSTATE, FRAME_BYTES, FRAMES, HEAD_BYTES, LAYERS, GRANULARITY, PAGE,
                )
            next_states += (state,)
        states = next_states
        chunk += 1
    if STORE_FINAL:
        slot = tl.load(Final + req)
        for ki in tl.static_range(K_TILES):
            k = (tl.program_id(2) * K_TILES + ki) * BK + tl.arange(0, BK)
            _store_chunk_state_tile(
                Storage, Payload, states[ki], slot, head, k, v, K, V, SS, LS, HS,
                LAYER, H, LOGSTATE, FRAME_BYTES, FRAMES, HEAD_BYTES, LAYERS, GRANULARITY, PAGE,
            )


def mamba2_prefill(xbc, keys, queries, values, decay, D, state_io: ChunkStateIO,
                  indices, chunk_size, *, log_io: ChunkLogIO | None = None, out=None,
                  steps=None, cumulative_gate=None):
    _, groups, state_dim = keys.shape
    heads = values.shape[1]
    head_dim = values.shape[-1]
    output = values.new_empty(values.shape) if out is None else out
    storage = state_io.storage
    logstate = state_io.payload_frames is not None
    requests = len(indices.cu_seqlens) - 1
    chunks = len(indices.chunk_indices)
    if cumulative_gate is None:
        cumulative_gate = chunk_local_cumsum(
            decay.unsqueeze(0), chunk_size=chunk_size, scale=1.4426950216,
            cu_seqlens=indices.cu_seqlens, chunk_indices=indices.chunk_indices,
        )
    hidden = torch.empty((chunks, heads, state_dim, head_dim), device=xbc.device, dtype=keys.dtype)
    state_config = prefill_state_config(requests, chunk_size)
    k_blocks = triton.cdiv(state_dim, 64)
    k_tiles = k_blocks
    if state_dim == 256 and head_dim == 64:
        # Independent K tiles carry disjoint checkpoint rows across the chunk loop.
        k_tiles = 1
        state_config = dict(BV=32, num_warps=4, num_stages=2)
    bv = state_config.pop("BV")
    _mamba2_prefill_state_kernel[(triton.cdiv(head_dim, bv), requests * heads, k_blocks // k_tiles)](
        keys, values, steps, cumulative_gate, storage,
        indices.cu_seqlens, indices.chunk_offsets, hidden,
        state_io.read_slots, state_io.chunk_write_slots, state_io.final_write_slots,
        state_io.payload_frames, None if log_io is None else log_io.slots,
        None if log_io is None else log_io.token_offsets,
        None if log_io is None else log_io.decay_frames,
        decay,
        heads, groups, state_dim, head_dim,
        64, bv, chunk_size, keys.stride(0), values.stride(0), k_tiles,
        0 if logstate else storage.stride(0), 0 if logstate else storage.stride(1),
        0 if logstate else storage.stride(2), state_io.layer,
        logstate, state_io.frame_bytes,
        0 if not logstate else state_io.payload_frames.shape[1],
        state_io.head_payload_bytes, state_io.num_layers, state_io.granularity,
        state_io.page_size, state_io.final_write_slots is not None, log_io is not None,
        0 if log_io is None else log_io.decay_record_bytes,
        heads if log_io is None else log_io.num_key_heads,
        **state_config,
    )
    chunk_fwd_o(
        queries.unsqueeze(0), keys.unsqueeze(0), values.unsqueeze(0), hidden.unsqueeze(0),
        g=cumulative_gate, scale=1., cu_seqlens=indices.cu_seqlens,
        chunk_indices=indices.chunk_indices, chunk_size=chunk_size, out=output.unsqueeze(0),
        skip=xbc[:, :heads * head_dim].view(1, len(xbc), heads, head_dim), skip_weight=D, value_steps=steps,
    )
    return output
