from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from logssms.tvm import call_cuda_ffi, load_jit, make_cpp_args
from logssms.utils import init_logger
from logssms.utils.torch_utils import make_device_vectors
from .tuning import construction_config, construction_tiles

if TYPE_CHECKING:
    from logssms.cache.logstate.frame_pool import MHALogStatePool


logger = init_logger(__name__)
_COPY_STATE_TILE = (64, 64, 4)


@functools.cache
def _load_logstate_module(page_size: int, head_k_dim: int, head_v_dim: int, granularity: int,
                          segmented_decay: bool = False):
    args = make_cpp_args(page_size, head_k_dim, head_v_dim, granularity, *((True,) if segmented_decay else ()))
    return load_jit(
        "logstate", *args,
        cuda_files=["logstate.cu"],
        cuda_wrappers=[("store", f"LogStateKernel<{args}>::store")],
    )


@functools.cache
def _load_construction_module(page_size: int, head_k_dim: int, head_v_dim: int, granularity: int,
                              segmented_decay: bool, tile_k: int, tile_v: int, warps: int):
    args = make_cpp_args(page_size, head_k_dim, head_v_dim, granularity, segmented_decay, tile_k, tile_v, warps)
    return load_jit(
        "logstate_construction", *args,
        cuda_files=["logstate_construction.cu"],
        cuda_wrappers=[
            ("restore", f"LogStateConstructionKernel<{args}>::restore"),
            ("copy", f"LogStateConstructionKernel<{args}>::copy"),
        ],
    )


def _construction_module(pool: MHALogStatePool, tile: tuple[int, int, int]):
    layout = pool.layout
    return _load_construction_module(
        pool.page_size, layout.head_k_dim, layout.head_v_dim, layout.granularity,
        pool.allocator.decay_full_frames > 0, *tile,
    )


def warmup_construction(pool: MHALogStatePool) -> None:
    layout = pool.layout
    tiles = construction_tiles(
        pool.recurrent_type, layers=layout.num_linear_layers, heads=layout.num_value_heads,
        state_dim=layout.head_k_dim, head_dim=layout.head_v_dim, device=pool.device,
    )
    tiles.add(_COPY_STATE_TILE)
    ordered = sorted(tiles)
    logger.info("Loading LogState construction modules (tile_k, tile_v, warps): %s", ordered)
    for tile in ordered:
        _construction_module(pool, tile)


def _construction_args(pool: MHALogStatePool) -> tuple:
    return (
        pool.storage,
        pool.payload_frame_table,
        pool.decay_frame_table,
    )


_DTYPE_CODES = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}


def _construction_dims(pool: MHALogStatePool) -> tuple:
    return (
        pool.layout.num_linear_layers,
        pool.layout.num_value_heads,
        pool.head_payload_bytes,
        pool.layout.log_decay_bytes,
        pool.layout.num_key_heads,
        _DTYPE_CODES[pool.dtype],
        _DTYPE_CODES[pool.state_dtype],
    )


def restore_log_state_chains(
    pool  : MHALogStatePool,
    chains: Sequence[tuple[int | None, Sequence[tuple[int, int, int]], int]],
) -> None:
    if not chains:
        return
    assert all(pool.allocator.slot(output).kind != "log" for _base, _logs, output in chains), (
        "State output required"
    )
    segments = [entry for _base, logs, _out in chains for entry in logs]
    tile_k, tile_v, warps, prefetch = construction_config(
        pool.recurrent_type, layers=pool.layout.num_linear_layers, heads=pool.layout.num_value_heads,
        state_dim=pool.layout.head_k_dim, head_dim=pool.layout.head_v_dim,
        tasks=len(chains), segments=len(segments), device=pool.device,
    )
    module = _construction_module(pool, (tile_k, tile_v, warps))
    offsets = [0]
    for _base, logs, _out in chains:
        offsets.append(offsets[-1] + len(logs))
    vectors = make_device_vectors([
        [-1 if base is None else base for base, _logs, _out in chains],
        offsets,
        [slot for slot, _begin, _end in segments],
        [begin for _slot, begin, _end in segments],
        [end for _slot, _begin, end in segments],
        [output for _base, _logs, output in chains],
    ], pool.device)
    call_cuda_ffi(module.restore,
        *_construction_args(pool),
        *vectors,
        *_construction_dims(pool),
        prefetch,
    )


def store_log_states(
    pool           : MHALogStatePool,
    slots          : torch.Tensor,
    token_offsets  : torch.Tensor,
    keys           : torch.Tensor,
    residual_values: torch.Tensor,
    decays         : torch.Tensor,
    layer          : int,
) -> None:
    if len(slots) == 0:
        return
    assert keys.is_cuda and keys.device == pool.device
    module = _load_logstate_module(
        pool.page_size, pool.layout.head_k_dim, pool.layout.head_v_dim, pool.layout.granularity,
        pool.allocator.decay_full_frames > 0,
    )
    call_cuda_ffi(module.store,
        pool.storage,
        pool.payload_frame_table,
        pool.decay_frame_table,
        slots.to(torch.int32).contiguous(),
        token_offsets.to(torch.int32).contiguous(),
        keys.contiguous(),
        residual_values.contiguous(),
        decays.float().contiguous(),
        layer,
        pool.head_payload_bytes,
        pool.layout.log_decay_bytes,
        pool.layout.num_linear_layers,
        pool.layout.num_key_heads,
    )


def copy_states(pool: MHALogStatePool, sources: Sequence[int], destinations: Sequence[int]) -> None:
    if not sources:
        return
    assert pool.device.type == "cuda"
    module = _construction_module(pool, _COPY_STATE_TILE)
    vectors = make_device_vectors([sources, destinations], pool.device)
    call_cuda_ffi(module.copy, *_construction_args(pool), *vectors, *_construction_dims(pool))
