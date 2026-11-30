import torch

from logssms.cache.logstate.frame_pool import MHALogStatePool


def decay_view(pool: MHALogStatePool, slot: int) -> torch.Tensor:
    record = pool.allocator.slot(slot)
    assert record.decay is not None
    size = pool.layout.log_decay_bytes
    begin = record.decay.index * size
    return pool.storage[record.decay.frame, begin:begin + size].view(torch.float32).view(
        pool.layout.num_linear_layers, pool.page_size, pool.layout.num_value_heads,
    )


def log_offsets(layout, positions, columns, layer, heads, *, value, head_bytes):
    key_size = layout.granularity * layout.num_key_heads * layout.head_k_dim
    layer_size = key_size + layout.granularity * layout.num_value_heads * layout.head_v_dim
    offset = (positions // layout.granularity * layout.num_linear_layers + layer) * layer_size
    if value:
        return offset + key_size + (heads * layout.granularity + positions % layout.granularity) * layout.head_v_dim + columns
    return offset + (heads * layout.granularity + positions % layout.granularity) * layout.head_k_dim + columns


def _head_indices(
    pool: MHALogStatePool, slot: int, layer: int, head: int, *, state: bool
) -> torch.Tensor:
    assert 0 <= layer < pool.layout.num_linear_layers
    assert 0 <= head < pool._num_value_heads
    layout = pool.layout
    target_dtype = pool.state_dtype if state else pool.dtype
    itemsize = target_dtype.itemsize
    if state:
        elements = torch.arange(layout.head_k_dim * layout.head_v_dim, device=pool.device)
        offsets = (layer * layout.num_value_heads + head) * pool.head_payload_bytes
        offsets = offsets + elements * itemsize
    else:
        positions = torch.arange(pool.page_size, device=pool.device)
        key = log_offsets(layout, positions[:, None], torch.arange(layout.head_k_dim, device=pool.device),
                          layer, head // (layout.num_value_heads // layout.num_key_heads),
                          value=False, head_bytes=pool.head_payload_bytes)
        value = log_offsets(layout, positions[:, None], torch.arange(layout.head_v_dim, device=pool.device),
                            layer, head, value=True, head_bytes=pool.head_payload_bytes)
        offsets = torch.cat((key.flatten(), value.flatten())) * itemsize
    frames = pool.payload_frame_table[slot, offsets // pool.frame_bytes].long()
    return frames * (pool.frame_bytes // itemsize) + offsets % pool.frame_bytes // itemsize


def head_view(
    pool: MHALogStatePool, slot: int, layer: int, head: int, *, state: bool
) -> torch.Tensor:
    """Read a logical State or Log head."""
    target_dtype = pool.state_dtype if state else pool.dtype
    result = pool.storage.view(target_dtype).flatten()[_head_indices(pool, slot, layer, head, state=state)]
    return result.view(pool.layout.head_k_dim, pool.layout.head_v_dim) if state else result


def write_head(
    pool: MHALogStatePool, slot: int, layer: int, head: int, values,
    *, state: bool, index=slice(None),
) -> None:
    target_dtype = pool.state_dtype if state else pool.dtype
    indices = _head_indices(pool, slot, layer, head, state=state)[index]
    values = torch.as_tensor(values, dtype=target_dtype, device=pool.device)
    pool.storage.view(target_dtype).flatten()[indices] = values.flatten() if values.ndim else values


def materialize_log(allocator, slot):
    retired = allocator.materialize_group((slot,))
    allocator.release_retirement(retired)
    return retired.frames


def materialize_pool_log(pool, slot):
    materialize_log(pool.allocator, slot)
    pool._write_descriptors([slot])


def seed_checkpoint_slot(pool, slot):
    pool.allocator.seed_checkpoint_slot(slot)
    pool._write_descriptors([slot])
