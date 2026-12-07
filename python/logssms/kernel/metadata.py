from __future__ import annotations

import linecache
from collections import deque
from functools import cache
from threading import local

import torch
import triton
import triton.language as tl


_cache_mapping_staging = local()
_CACHE_MAPPING_STAGING_CAPACITY = 256


def _stage_cache_mapping(regions: torch.Tensor, device: torch.device) -> torch.Tensor:
    # Each host thread owns its buffers. Events protect reuse across CUDA streams.
    if not hasattr(_cache_mapping_staging, "devices"):
        _cache_mapping_staging.devices = {}
    pending = _cache_mapping_staging.devices.get(device)
    if pending is None:
        pending = _cache_mapping_staging.devices[device] = deque()

    host = None
    if pending and pending[0][1].query():
        host, event = pending.popleft()
    elif len(pending) == _CACHE_MAPPING_STAGING_CAPACITY:
        host, event = pending.popleft()
        event.synchronize()
    else:
        event = torch.cuda.Event()
    if host is None or len(host) < len(regions):
        capacity = max(len(regions), 2 * len(host) if host is not None else 1)
        with torch.inference_mode(False):
            host = torch.empty((capacity, 5), dtype=torch.int32, device="cpu", pin_memory=True)

    staging = host[:len(regions)]
    staging.copy_(regions)
    packet = staging.to(device, non_blocking=True)
    event.record(torch.cuda.current_stream(device))
    pending.append((host, event))
    return packet


@triton.jit
def _cache_mapping_kernel(
    regions, page_table, state_table,
    page_stride: tl.constexpr, state_stride: tl.constexpr, BLOCK: tl.constexpr,
):
    region = tl.program_id(0) * 5
    row = tl.load(regions + region).to(tl.int64)
    begin = tl.load(regions + region + 1)
    end = tl.load(regions + region + 2)
    page = tl.load(regions + region + 3)
    state = tl.load(regions + region + 4)
    offset = tl.arange(0, BLOCK)
    mask = begin + offset < end
    tl.store(page_table + row * page_stride + begin + offset, page + offset, mask=mask)
    tl.store(state_table + row * state_stride + begin + offset, state, mask=mask)


def write_cache_mapping(
    regions: torch.Tensor | list[tuple[int, int, int, int, int]],
    page_table: torch.Tensor,
    state_table: torch.Tensor,
    page_size: int,
) -> None:
    if len(regions) == 0:
        return
    if page_table.is_cuda:
        if not isinstance(regions, torch.Tensor):
            regions = torch.tensor(regions, dtype=torch.int32, device="cpu")
        packet = _stage_cache_mapping(regions, page_table.device)
        _cache_mapping_kernel[(len(regions),)](
            packet, page_table, state_table,
            page_stride=page_table.stride(0), state_stride=state_table.stride(0),
            BLOCK=triton.next_power_of_2(page_size),
        )
    else:
        if isinstance(regions, torch.Tensor):
            regions = regions.tolist()
        for row, begin, end, page, state in regions:
            page_table[row, begin:end] = torch.arange(page, page + end - begin, dtype=page_table.dtype)
            state_table[row, begin:end] = state


@triton.jit
def _slot_descriptors_kernel(
    indices, payload, conv, decay, payload_table, conv_table, decay_table,
    PAYLOAD: tl.constexpr, CONV: tl.constexpr, DECAY: tl.constexpr, CLEAR: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(indices + row).to(tl.int64)
    column = tl.arange(0, BLOCK)
    if CLEAR:
        p, c, d = -1, -1, -1
    else:
        p = tl.load(payload + row * PAYLOAD + column, mask=column < PAYLOAD, other=-1)
        c = tl.load(conv + row * CONV + column, mask=column < CONV, other=-1)
        d = tl.load(decay + row * DECAY + column, mask=column < DECAY, other=-1)
    tl.store(payload_table + slot * PAYLOAD + column, p, mask=column < PAYLOAD)
    tl.store(conv_table + slot * CONV + column, c, mask=column < CONV)
    tl.store(decay_table + slot * DECAY + column, d, mask=column < DECAY)


def write_slot_descriptors(indices, payload, conv, decay, payload_table, conv_table, decay_table):
    if not indices.numel():
        return
    width = conv_table.shape[1] * conv_table.shape[2]
    _slot_descriptors_kernel[(indices.numel(),)](
        indices, payload, conv, decay, payload_table, conv_table, decay_table,
        PAYLOAD=payload_table.shape[1], CONV=width, DECAY=decay_table.shape[1], CLEAR=payload is None,
        BLOCK=triton.next_power_of_2(max(payload_table.shape[1], width, decay_table.shape[1])),
        num_warps=1,
    )


@cache
def _metadata_kernel(padding: bool, fields: int):
    names = ("src", "dst", "length", "capacity", "fill", "tail") if padding else (
        "src", "dst", "length", "src_stride", "dst_stride",
    )
    arguments = [f"{name}{i}" for i in range(fields) for name in names]
    name = f"metadata_{'pad' if padding else 'copy'}_{fields}"
    lines = [f"def {name}({', '.join(arguments)}, BLOCK: tl.constexpr):",
             "    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)"]
    for i in range(fields):
        if padding:
            lines.extend([
                f"    value = tl.load(src{i} + offset, offset < length{i}, other=0)",
                f"    fill = tl.where(tail{i} >= 0, tl.where(offset % 2 == 1, tail{i}, 0), fill{i})",
                f"    value = tl.where(offset < length{i}, value, fill)",
                f"    tl.store(dst{i} + offset, value, offset < capacity{i})",
            ])
        else:
            lines.extend([
                f"    value = tl.load(src{i} + offset * src_stride{i}, offset < length{i}, other=0)",
                f"    tl.store(dst{i} + offset * dst_stride{i}, value, offset < length{i})",
            ])
    source = "\n".join(lines) + "\n"
    filename = f"<logssms.{name}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {"tl": tl, "__name__": __name__}
    exec(compile(source, filename, "exec"), namespace)
    return triton.jit(namespace[name], do_not_specialize=arguments)


def copy_metadata(sources, outputs):
    if not outputs or len(sources) != len(outputs):
        raise ValueError("metadata copies require equally sized nonempty source/output groups")
    counts = tuple(output.numel() for output in outputs)
    if any(source.numel() != count for source, count in zip(sources, counts)):
        raise ValueError("metadata copies require matching source/output tensor lengths")
    count = max(counts)
    if count == 0:
        return
    if outputs[0].is_cuda:
        def stride(tensor):
            if tensor.is_contiguous():
                return 1
            if tensor.ndim == 1:
                return tensor.stride(0)
            raise ValueError("metadata copies require contiguous tensors or strided vectors")
        arguments = tuple(value for src, dst, n in zip(sources, outputs, counts)
                          for value in (src, dst, n, stride(src), stride(dst)))
        _metadata_kernel(False, len(outputs))[(triton.cdiv(count, 128),)](
            *arguments, BLOCK=128, num_warps=1,
        )
    else:
        for source, output in zip(sources, outputs, strict=True):
            output.copy_(source)


def pad_metadata(sources, outputs, fills, chunk_tails):
    if not outputs:
        return
    counts = tuple(t.numel() for t in outputs)
    if outputs[0].is_cuda:
        arguments = tuple(value for src, dst, n, fill, tail in zip(sources, outputs, counts, fills, chunk_tails)
                          for value in (src, dst, src.numel(), n, fill, tail))
        _metadata_kernel(True, len(outputs))[(triton.cdiv(max(counts), 128),)](
            *arguments, BLOCK=128, num_warps=1,
        )
    else:
        for src, dst, fill, tail in zip(sources, outputs, fills, chunk_tails):
            dst.fill_(fill)
            if tail >= 0:
                dst[:, 1] = tail
            dst[:len(src)].copy_(src)


@triton.jit(do_not_specialize=["count"])
def _logstate_prefill_conv_kernel(logs, offsets, plan, output, count,
                                  GRANULARITY: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < count
    write = tl.load(plan + row, mask, other=-1) == 1
    slot = tl.load(logs + row, mask & write, other=-1)
    position = tl.load(offsets + row, mask & write, other=0)
    tl.store(output + row, slot, mask)
    tl.store(output + count + row, position // GRANULARITY, mask)


def make_logstate_prefill_conv(logs, offsets, plan, granularity):
    count = logs.numel()
    output = torch.empty((2, count), dtype=logs.dtype, device=logs.device)
    if logs.is_cuda:
        _logstate_prefill_conv_kernel[(triton.cdiv(count, 128),)](
            logs, offsets, plan, output, count, GRANULARITY=granularity, BLOCK=128, num_warps=1,
        )
    else:
        write = plan[:count] == 1
        output[0] = torch.where(write, logs, -1)
        output[1] = torch.where(write, offsets // granularity, 0)
    return output.unbind(0)


@triton.jit
def _batch_mapping_kernel(
    tables, cached, cu_q, page_table,
    positions, input_rows, input_cols, out_loc,
    cu_k, page_indices, table_stride: tl.constexpr, page_size: tl.constexpr,
    padding, padding_after, dummy_row, PAGED: tl.constexpr, BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(cu_q + req)
    end = tl.load(cu_q + req + 1)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < end - start
    output_start = start + tl.where(req >= padding_after, padding, 0)
    row = tl.load(tables + req).to(tl.int64)
    column = tl.load(cached + req) + offsets
    loc = tl.load(page_table + row * table_stride + column, mask=mask, other=0)
    tl.store(positions + output_start + offsets, column, mask=mask)
    tl.store(input_rows + output_start + offsets, row, mask=mask)
    tl.store(input_cols + output_start + offsets, column, mask=mask)
    tl.store(out_loc + output_start + offsets, loc, mask=mask)
    if req + 1 == padding_after:
        pad_mask = offsets < padding
        tl.store(positions + end + offsets, 0, mask=pad_mask)
        tl.store(input_rows + end + offsets, dummy_row, mask=pad_mask)
        tl.store(input_cols + end + offsets, 0, mask=pad_mask)
        tl.store(out_loc + end + offsets, -1, mask=pad_mask)
    if PAGED:
        page_start = tl.load(cu_k + req)
        page_end = tl.load(cu_k + req + 1)
        page_mask = offsets < page_end - page_start
        values = tl.load(page_table + row * table_stride + offsets * page_size,
                         mask=page_mask, other=0)
        tl.store(page_indices + page_start + offsets, values // page_size, mask=page_mask)


@triton.jit
def _paged_indices_kernel(
    tables, cu_k, page_table, indices,
    table_stride: tl.constexpr, page_size: tl.constexpr, BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(cu_k + req)
    end = tl.load(cu_k + req + 1)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(tables + req).to(tl.int64)
    mask = offsets < end - start
    values = tl.load(page_table + row * table_stride + offsets * page_size, mask=mask, other=0)
    tl.store(indices + start + offsets, values // page_size, mask=mask)


def make_batch_mapping(indices, page_table, *, decode=False, dummy_row=0):
    device = page_table.device
    rows = indices.num_tokens + indices.prefill_padding
    positions = torch.empty(rows, dtype=torch.int32, device=device)
    mapping = torch.empty((2, triton.cdiv(rows, 2) * 2), dtype=torch.int64, device=device)[:, :rows]
    out_loc = torch.empty(rows, dtype=page_table.dtype, device=device)
    page_indices = torch.empty(indices.num_pages, dtype=page_table.dtype, device=device) if decode else None
    if rows:
        width = max(indices.max_extend_len, indices.max_pages) if decode else indices.max_extend_len
        width = max(width, indices.prefill_padding)
        _batch_mapping_kernel[(len(indices.table_ids), triton.cdiv(width, 256))](
            indices.table_ids, indices.cached_lens, indices.cu_seqlens_q_gpu,
            page_table, positions, mapping[0], mapping[1], out_loc,
            indices.cu_seqlens_k_gpu, page_indices,
            table_stride=page_table.stride(0), page_size=indices.page_size,
            padding=indices.prefill_padding, padding_after=indices.padding_after,
            dummy_row=dummy_row, PAGED=decode, BLOCK=256,
        )
    indices.page_indices = page_indices
    return positions, (mapping[0], mapping[1]), out_loc


def gather_paged_indices(indices, page_table):
    if indices.page_indices is not None:
        return indices.page_indices
    output = torch.empty(indices.num_pages, dtype=page_table.dtype, device=page_table.device)
    if indices.num_pages:
        _paged_indices_kernel[(len(indices.table_ids), triton.cdiv(indices.max_pages, 256))](
            indices.table_ids, indices.cu_seqlens_k_gpu, page_table, output,
            table_stride=page_table.stride(0), page_size=indices.page_size, BLOCK=256,
        )
    return output


@triton.jit(do_not_specialize=["count"])
def _project_kv_indices(indices, table, output, count, out_stride: tl.constexpr,
                        PAGE_FRAMES: tl.constexpr, LAYER_STRIPES: tl.constexpr,
                        FRAME_STRIPES: tl.constexpr, BLOCK: tl.constexpr):
    layer = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical = tl.load(indices + i, i < count, other=0)
    page = (logical // LAYER_STRIPES).to(tl.int64)
    if LAYER_STRIPES == 1:
        physical = tl.load(table + page * PAGE_FRAMES + layer, i < count, other=0)
    else:
        stripe = layer * LAYER_STRIPES + logical % LAYER_STRIPES
        frame = tl.load(table + page * PAGE_FRAMES + stripe // FRAME_STRIPES, i < count, other=0)
        physical = frame * FRAME_STRIPES + stripe % FRAME_STRIPES
    tl.store(output + layer * out_stride + i, physical, i < count)


def project_kv_indices(indices, table, output, layer_stripes, frame_stripes):
    if not indices.numel():
        return
    assert output.shape[1] >= indices.numel()
    _project_kv_indices[(triton.cdiv(indices.numel(), 256), output.shape[0])](
        indices, table, output, indices.numel(), output.stride(0),
        table.shape[1], layer_stripes, frame_stripes, 256,
    )


@triton.jit(do_not_specialize=["count", "output_stride"], do_not_specialize_on_alignment=["out_loc"])
def _linear_slots_kernel(
    tables, cached, state_table, work_table, out_loc,
    output, count, output_stride, table_stride: tl.constexpr,
    table_width: tl.constexpr,
    work_stride: tl.constexpr, page_size: tl.constexpr,
    LOGSTATE: tl.constexpr, BLOCK: tl.constexpr,
):
    req = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = req < count
    row = tl.load(tables + req, mask=mask, other=0).to(tl.int64)
    pos = tl.load(cached + req, mask=mask, other=1)
    if LOGSTATE:
        work = tl.load(work_table + row * work_stride, mask=mask, other=0)
        log = tl.load(state_table + row * table_stride + pos, mask=mask, other=0)
        offset = tl.load(out_loc + req, mask=mask, other=0) % page_size
        tl.store(output + req, work, mask=mask)
        tl.store(output + output_stride + req, log, mask=mask)
        tl.store(output + 2 * output_stride + req, offset, mask=mask)
        tl.store(output + 3 * output_stride + req, 0, mask=mask)
    else:


        previous = tl.where(pos > 0, pos - 1, table_width - 1)
        read = tl.load(state_table + row * table_stride + previous, mask=mask, other=0)
        write = tl.load(state_table + row * table_stride + pos, mask=mask, other=0)
        tl.store(output + 2 * req, read, mask=mask)
        tl.store(output + 2 * req + 1, write, mask=mask)


def gather_linear_slots(indices, state_table, *, work_table=None, out_loc=None, page_size=1):
    count = len(indices.table_ids)
    logstate = work_table is not None
    stride = triton.cdiv(count, 4) * 4 if logstate else 0
    output = torch.empty((4, stride) if logstate else (count, 2),
                         dtype=torch.int32 if logstate else torch.int64,
                         device=state_table.device)
    if count:
        _linear_slots_kernel[(triton.cdiv(count, 128),)](
            indices.table_ids, indices.cached_lens, state_table, work_table, out_loc, output,
            count=count, output_stride=stride, table_stride=state_table.stride(0),
            table_width=state_table.shape[1],
            work_stride=work_table.stride(0) if logstate else 0,
            page_size=page_size, LOGSTATE=logstate, BLOCK=128,
        )
    return output[:, :count] if logstate else output
