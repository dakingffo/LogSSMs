from __future__ import annotations

import functools
import inspect
from collections import deque
from contextlib import contextmanager
from threading import local
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


_host_staging = local()
_HOST_STAGING_CAPACITY = 256


def stage_cpu_to_device(source: torch.Tensor, device: torch.device, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    import torch

    if device.type != "cuda" or source.device.type != "cpu" or not source.numel():
        return source.to(device=device, dtype=dtype, non_blocking=True)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dtype = source.dtype if dtype is None else dtype
    if not hasattr(_host_staging, "rings"):
        _host_staging.rings = {}
    key = (device, dtype)
    ring = _host_staging.rings.get(key)
    if ring is None:
        ring = _host_staging.rings[key] = deque()

    host = None
    if ring and ring[0][1].query():
        host, event = ring.popleft()
    elif len(ring) == _HOST_STAGING_CAPACITY:
        host, event = ring.popleft()
        event.synchronize()
    else:
        event = torch.cuda.Event()
    size = source.numel()
    if host is None or host.numel() < size:
        capacity = max(size, 2 * host.numel() if host is not None else 1)
        with torch.inference_mode(False):
            host = torch.empty(capacity, dtype=dtype, device="cpu", pin_memory=True)

    staging = host[:size].view(source.shape)
    staging.copy_(source)
    packed = staging.to(device, non_blocking=True)
    event.record(torch.cuda.current_stream(device))
    ring.append((host, event))
    return packed


def make_device_vectors(vectors, device, *, dtype=None):
    import torch

    device = torch.device(device)
    offsets = [0]
    flat = []
    for values in vectors:
        flat.extend(values)
        offsets.append(len(flat))
    host = torch.as_tensor(flat, dtype=torch.int32 if dtype is None else dtype, device="cpu")
    packed = stage_cpu_to_device(host, device)
    return tuple(packed[begin:end] for begin, end in zip(offsets, offsets[1:]))


@contextmanager
def torch_dtype(dtype: torch.dtype):
    import torch

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def nvtx_annotate(name: str, layer_id_field: str | None = None):
    import torch.cuda.nvtx as nvtx

    def decorator(fn):
        if inspect.isgeneratorfunction(fn):
            @functools.wraps(fn)
            def generator_wrapper(self, *args, **kwargs):
                display_name = name
                if layer_id_field and hasattr(self, layer_id_field):
                    display_name = name.format(getattr(self, layer_id_field))
                with nvtx.range(display_name):
                    yield from fn(self, *args, **kwargs)
            return generator_wrapper
        else:
            @functools.wraps(fn)
            def wrapper(self, *args, **kwargs):
                display_name = name
                if layer_id_field and hasattr(self, layer_id_field):
                    display_name = name.format(getattr(self, layer_id_field))
                with nvtx.range(display_name):
                    return fn(self, *args, **kwargs)
            return wrapper

    return decorator
