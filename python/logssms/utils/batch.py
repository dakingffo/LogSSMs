from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from threading import local

import numpy as np
import torch

from logssms.core import ChunkedRequest


_decode_staging = local()
_DECODE_STAGING_RING_SIZE = 8


@lru_cache(maxsize=32)
def _decode_cu_q(size: int) -> np.ndarray:
    return np.arange(size + 1, dtype=np.int32)


def _decode_host_buffer(size: int, device: torch.device):
    event = ring = None
    if device.type == "cuda":
        if not hasattr(_decode_staging, "cuda"):
            _decode_staging.cuda = {}
        ring = _decode_staging.cuda.get(device)
        if ring is None:
            ring = _decode_staging.cuda[device] = deque()
        if ring and ring[0][2].query():
            host, values, event = ring.popleft()
        elif len(ring) == _DECODE_STAGING_RING_SIZE:
            host, values, event = ring.popleft()
            event.synchronize()
        else:
            host = values = None
            event = torch.cuda.Event()
    else:
        host, values = getattr(_decode_staging, "cpu", (None, None))
    if host is None or host.numel() < size:
        capacity = max(size, 2 * host.numel() if host is not None else 1)
        host = torch.empty(capacity, dtype=torch.int32, device="cpu", pin_memory=ring is not None)
        values = host.numpy()
    if ring is None:
        _decode_staging.cpu = (host, values)
    return host, values, event, ring


@dataclass
class BatchIndices:
    table_ids          : torch.Tensor
    cached_lens        : torch.Tensor
    previous_positions : torch.Tensor
    seq_lens_cpu       : torch.Tensor
    seq_lens_gpu       : torch.Tensor
    cu_seqlens_q_cpu   : torch.Tensor
    cu_seqlens_q_gpu   : torch.Tensor
    cu_seqlens_k_cpu   : torch.Tensor
    cu_seqlens_k_gpu   : torch.Tensor
    last_page_len_cpu  : torch.Tensor
    replay_counts      : torch.Tensor
    write_tuple        : tuple[torch.Tensor, torch.Tensor]
    page_size          : int
    num_tokens         : int
    num_pages          : int
    max_extend_len     : int
    max_pages          : int
    sample_tuple       : tuple[torch.Tensor, torch.Tensor]
    prefill_padding    : int = 0
    padding_after     : int = 0
    token_table_ids    : torch.Tensor | None = None
    page_indices      : torch.Tensor | None = None

    @classmethod
    def make(cls, batch, device, page_size: int):
        return cls._make(batch, device, page_size)[0]

    @classmethod
    def make_mixed(cls, batch, device, page_size: int):
        return cls._make(batch, device, page_size, split=batch.prefill_count)

    @classmethod
    def make_prefill_graph(cls, batch, device, page_size: int):
        assert batch.is_prefill and batch.prefill_token_capacity >= batch.prefill_tokens
        return cls._make_general(batch, device, page_size)[0]

    @classmethod
    def _make_decode(cls, batch, device: torch.device, page_size: int):
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        reqs = batch.padded_reqs
        n = len(reqs)
        if not n:
            return None
        real = len(batch.reqs)
        counts = batch.cache_metadata.replay_counts if batch.cache_metadata is not None else None
        assert counts is None or len(counts) == n

        # Keep the CPU fields contiguous for a single snapshot and align every vector.
        stride = (n + 4) // 4 * 4
        tail_stride = (real + 3) // 4 * 4
        tail_start = 8 * stride
        host, values, event, ring = _decode_host_buffer(tail_start + 4 * tail_stride, device)
        lengths, cu_q, cu_k, last_page, tables, cached, previous, replay = (
            values[:tail_start].reshape(8, stride)
        )
        write_tables, write_positions, sample_tokens, sample_requests = (
            values[tail_start:tail_start + 4 * tail_stride].reshape(4, tail_stride)
        )

        cu_k[0] = 0
        num_pages = max_pages = selected = 0
        for i, req in enumerate(reqs):
            length = req.device_len
            start = req.cached_len
            if length - start != 1:
                return None
            table = req.table_idx
            pages, offset = divmod(start, page_size)
            pages += 1
            num_pages += pages
            max_pages = max(max_pages, pages)
            tables[i] = table
            cached[i] = start
            previous[i] = start - 1
            lengths[i] = length
            cu_k[i + 1] = num_pages
            last_page[i] = offset + 1
            if i < real and not isinstance(req, ChunkedRequest):
                write_tables[selected] = table
                write_positions[selected] = length if req.can_decode else -1
                sample_tokens[selected] = i
                sample_requests[selected] = i
                selected += 1
        cu_q[:n + 1] = _decode_cu_q(n)
        replay[:n] = counts if counts is not None else 0

        end = tail_start + 3 * tail_stride + selected if selected else tail_start
        staging = host[:end]
        if ring is not None:
            # FlashInfer can consume these tensors asynchronously after this transfer.
            # Give the batch its own pinned storage so the ring can be reused independently.
            cpu = torch.empty(4 * stride, dtype=torch.int32, device="cpu", pin_memory=True)
            cpu.copy_(host[:4 * stride])
            packed = staging.to(device, non_blocking=True)
            event.record(torch.cuda.current_stream(device))
            ring.append((host, values, event))
        else:
            packed = staging.to(device, copy=True)
            cpu = packed

        tail = packed[tail_start:].to(torch.int64)
        write_tables, write_positions, sample_tokens, sample_requests = (
            tail[i * tail_stride:i * tail_stride + selected] for i in range(4)
        )
        return cls(
            packed[4 * stride:4 * stride + n],
            packed[5 * stride:5 * stride + n],
            packed[6 * stride:6 * stride + n],
            cpu[:n], packed[:n],
            cpu[stride:stride + n + 1], packed[stride:stride + n + 1],
            cpu[2 * stride:2 * stride + n + 1], packed[2 * stride:2 * stride + n + 1],
            cpu[3 * stride:3 * stride + n], packed[7 * stride:7 * stride + n],
            (write_tables, write_positions), page_size, n, num_pages, 1, max_pages,
            (sample_tokens, sample_requests),
        )

    @classmethod
    def _make(cls, batch, device, page_size: int, split: int | None = None):
        if batch.is_decode and split is None:
            decode = cls._make_decode(batch, device, page_size)
            if decode is not None:
                return (decode,)
        return cls._make_general(batch, device, page_size, split)

    @classmethod
    def _make_general(cls, batch, device, page_size: int, split: int | None = None):
        reqs = batch.padded_reqs
        tables = [req.table_idx for req in reqs]
        cached = [req.cached_len for req in reqs]
        lengths = [req.device_len for req in reqs]
        extended = [length - start for length, start in zip(lengths, cached)]
        pages = [(length + page_size - 1) // page_size for length in lengths]
        cu_q = list(accumulate(extended, initial=0))
        cu_k = list(accumulate(pages, initial=0))
        padding_after = batch.prefill_count if batch.prefill_token_capacity else 0
        padding = max(0, batch.prefill_token_capacity - cu_q[padding_after]) if padding_after else 0
        counts = batch.cache_metadata.replay_counts if batch.cache_metadata is not None else None
        if counts is None:
            counts = [0] * len(reqs)
        assert len(counts) == len(reqs)
        groups = [(0, len(reqs))]
        if split is not None:
            groups += [(0, split), (split, len(reqs))]
        descriptions = []
        flat = []
        for begin, end in groups:
            selected = [i for i in range(begin, min(end, len(batch.reqs)))
                        if not batch.is_verify and not isinstance(reqs[i], ChunkedRequest)]
            q = [v - cu_q[begin] for v in cu_q[begin:end + 1]]
            k = [v - cu_k[begin] for v in cu_k[begin:end + 1]]
            vectors = (tables[begin:end], cached[begin:end],
                       [p - 1 for p in cached[begin:end]], lengths[begin:end], q, k,
                       [(length - 1) % page_size + 1 for length in lengths[begin:end]],
                       counts[begin:end], [tables[i] for i in selected],
                       [reqs[i].device_len if reqs[i].can_decode else -1 for i in selected],
                       [cu_q[i + 1] - cu_q[begin] - 1 + (padding if begin == 0 and i >= padding_after else 0)
                        for i in selected],
                       [i - begin for i in selected])
            boundaries = []
            for vector in vectors:
                flat.extend([0] * (-len(flat) % 4))
                start = len(flat)
                flat.extend(vector)
                boundaries.append((start, len(flat)))
            descriptions.append((begin, end, q, k, boundaries))
        host = torch.tensor(flat, dtype=torch.int32, pin_memory=device.type == "cuda")
        packed = host.to(device, non_blocking=True)
        write_packet = packed.to(torch.int64)
        packets = []
        for begin, end, q, k, boundaries in descriptions:
            cpu = tuple(host[a:b] for a, b in boundaries)
            gpu = tuple(packed[a:b] for a, b in boundaries)
            packets.append(cls(
                gpu[0], gpu[1], gpu[2], cpu[3], gpu[3], cpu[4], gpu[4],
                cpu[5], gpu[5], cpu[6], gpu[7],
                tuple(write_packet[a:b] for a, b in boundaries[8:10]),
                page_size, q[-1], k[-1], max(extended[begin:end]), max(pages[begin:end]),
                tuple(write_packet[a:b] for a, b in boundaries[10:12]),
                padding if begin == 0 and end == len(reqs) else 0,
                padding_after if begin == 0 and end == len(reqs) else 0,
            ))
        return tuple(packets)
