import triton
import triton.language as tl


@triton.jit
def slotted_state_offset(slot, layer, SLOT_STRIDE: tl.constexpr, LAYER_STRIDE: tl.constexpr):
    return slot.to(tl.int64) * SLOT_STRIDE + layer.to(tl.int64) * LAYER_STRIDE


@triton.jit
def state_pointer(
    storage, frames, slot, layer, head, elements,
    HEADS: tl.constexpr, HEAD_BYTES: tl.constexpr,
    FRAME_BYTES: tl.constexpr, FRAMES_PER_SLOT: tl.constexpr,
):
    byte_offset = (layer * HEADS + head) * HEAD_BYTES
    if HEAD_BYTES <= FRAME_BYTES:
        frame = tl.load(frames + slot * FRAMES_PER_SLOT + byte_offset // FRAME_BYTES,
                        mask=slot >= 0, other=0)
        return (storage.to(tl.pointer_type(tl.uint8)) + frame.to(tl.int64) * FRAME_BYTES
                + byte_offset % FRAME_BYTES).to(storage.dtype) + elements
    byte_offset += elements * storage.dtype.element_ty.primitive_bitwidth // 8
    frame = tl.load(frames + slot * FRAMES_PER_SLOT + byte_offset // FRAME_BYTES,
                    mask=slot >= 0, other=0)
    return (storage.to(tl.pointer_type(tl.uint8)) + frame.to(tl.int64) * FRAME_BYTES
            + byte_offset % FRAME_BYTES).to(storage.dtype)


@triton.jit
def _log_pointer(
    storage, frames, slot, layer, head, positions, columns,
    LAYERS: tl.constexpr, HEADS: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr, GRANULARITY: tl.constexpr,
    PAGE_SIZE: tl.constexpr, HEAD_BYTES: tl.constexpr,
    FRAME_BYTES: tl.constexpr, FRAMES_PER_SLOT: tl.constexpr,
    VALUE: tl.constexpr,
    KEY_HEADS: tl.constexpr = 0,
):
    key_heads: tl.constexpr = KEY_HEADS if KEY_HEADS != 0 else HEADS
    key_size: tl.constexpr = GRANULARITY * key_heads * K
    layer_size: tl.constexpr = key_size + GRANULARITY * HEADS * V
    dim: tl.constexpr = V if VALUE else K
    index = head if VALUE else head // (HEADS // key_heads)
    offset = (positions // GRANULARITY * LAYERS + layer) * layer_size
    offset += (key_size if VALUE else 0) + (index * GRANULARITY + positions % GRANULARITY) * dim
    if ((FRAME_BYTES % (dim * 2) == 0 and layer_size % dim == 0)
        and (not VALUE or key_size % dim == 0)):
        row_bytes = offset * 2
        frame = tl.load(frames + slot * FRAMES_PER_SLOT + row_bytes // FRAME_BYTES,
                        mask=(slot >= 0) & (positions >= 0) & (positions < PAGE_SIZE), other=0)
        return (storage.to(tl.pointer_type(tl.uint8)) + frame.to(tl.int64) * FRAME_BYTES
                + row_bytes % FRAME_BYTES).to(storage.dtype) + columns
    byte_offset = (offset + columns) * 2
    frame = tl.load(frames + slot * FRAMES_PER_SLOT + byte_offset // FRAME_BYTES,
                    mask=(slot >= 0) & (positions >= 0) & (positions < PAGE_SIZE), other=0)
    return (storage.to(tl.pointer_type(tl.uint8)) + frame.to(tl.int64) * FRAME_BYTES
            + byte_offset % FRAME_BYTES).to(storage.dtype)


@triton.jit
def log_pointer(
    storage, frames, slot, layer, head, positions, columns,
    LAYERS: tl.constexpr, HEADS: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr, GRANULARITY: tl.constexpr,
    PAGE_SIZE: tl.constexpr, HEAD_BYTES: tl.constexpr,
    FRAME_BYTES: tl.constexpr, FRAMES_PER_SLOT: tl.constexpr,
    VALUE: tl.constexpr, KEY_HEADS: tl.constexpr = 0,
    start=None, end=None,
):
    key_heads: tl.constexpr = KEY_HEADS if KEY_HEADS != 0 else HEADS
    dim: tl.constexpr = V if VALUE else K
    key_size: tl.constexpr = GRANULARITY * key_heads * K
    layer_size: tl.constexpr = key_size + GRANULARITY * HEADS * V
    aligned: tl.constexpr = ((FRAME_BYTES % (GRANULARITY * dim * 2) == 0)
                            & (layer_size % (GRANULARITY * dim) == 0)
                            & ((not VALUE) | (key_size % (GRANULARITY * dim) == 0)))
    if start is not None and end is not None:
        if aligned:
            if (start // GRANULARITY == (end - 1) // GRANULARITY) | (start == end):
                index = head if VALUE else head // (HEADS // key_heads)
                head_offset = (start // GRANULARITY * LAYERS + layer) * layer_size
                head_offset += (key_size if VALUE else 0) + index * GRANULARITY * dim
                head_bytes = head_offset * 2
                frame = tl.load(frames + slot * FRAMES_PER_SLOT + head_bytes // FRAME_BYTES,
                                mask=(slot >= 0) & (start >= 0) & (start < PAGE_SIZE), other=0)
                base = (storage.to(tl.pointer_type(tl.uint8)) + frame.to(tl.int64) * FRAME_BYTES
                        + head_bytes % FRAME_BYTES).to(storage.dtype)
                pointer = base + positions % GRANULARITY * dim + columns
            else:
                pointer = _log_pointer(
                    storage, frames, slot, layer, head, positions, columns,
                    LAYERS, HEADS, K, V, GRANULARITY, PAGE_SIZE, HEAD_BYTES,
                    FRAME_BYTES, FRAMES_PER_SLOT, VALUE, KEY_HEADS,
                )
            return pointer
    return _log_pointer(
        storage, frames, slot, layer, head, positions, columns,
        LAYERS, HEADS, K, V, GRANULARITY, PAGE_SIZE, HEAD_BYTES,
        FRAME_BYTES, FRAMES_PER_SLOT, VALUE, KEY_HEADS,
    )


@triton.jit
def conv_pointer(storage, frames, slot, granule, elements,
                 GRANULES: tl.constexpr, FRAMES: tl.constexpr,
                 FRAME_ELEMS: tl.constexpr, valid=True):
    if FRAMES == 1:
        frame = tl.load(frames + slot * GRANULES + granule, slot >= 0, other=0)
        return storage + frame.to(tl.int64) * FRAME_ELEMS + elements
    frame = tl.load(frames + (slot * GRANULES + granule) * FRAMES + elements // FRAME_ELEMS,
                    (slot >= 0) & valid, other=0)
    return storage + frame.to(tl.int64) * FRAME_ELEMS + elements % FRAME_ELEMS


@triton.jit
def decay_pointer(storage, frames, slot, elements, mask,
                  FRAME_BYTES: tl.constexpr, DECAY_BYTES: tl.constexpr):
    memory = storage.to(tl.pointer_type(tl.uint8))
    if DECAY_BYTES <= FRAME_BYTES:
        frame = tl.load(frames + slot * 2, mask, other=0).to(tl.int64)
        tail = tl.load(frames + slot * 2 + 1, mask, other=0)
        return (memory + frame * FRAME_BYTES + tail * DECAY_BYTES).to(tl.pointer_type(tl.float32)) + elements

    FULL: tl.constexpr = DECAY_BYTES // FRAME_BYTES
    TAIL: tl.constexpr = DECAY_BYTES % FRAME_BYTES
    row = frames + slot.to(tl.int64) * (FULL + 2)
    byte_offset = elements * 4
    part = byte_offset // FRAME_BYTES
    offset = byte_offset % FRAME_BYTES
    if TAIL:
        in_tail = part == FULL
        frame = tl.load(row + tl.where(in_tail, 0, part + 2), mask, other=0).to(tl.int64)
        tail = tl.load(row + tl.where(in_tail, 1, 0), mask & in_tail, other=0)
        offset += tail * TAIL
    else:
        frame = tl.load(row + part + 2, mask, other=0).to(tl.int64)
    return (memory + frame * FRAME_BYTES + offset).to(tl.pointer_type(tl.float32))


@triton.jit
def state_tile_pointer(storage, frames, base, slot, layer, head, rows, cols,
                       HEADS: tl.constexpr, HEAD_BYTES: tl.constexpr, FRAME_BYTES: tl.constexpr,
                       FRAMES_PER_SLOT: tl.constexpr, V: tl.constexpr):
    if HEAD_BYTES <= FRAME_BYTES:
        return base + rows[:, None] * V + cols[None, :]
    else:
        STATE_BYTES: tl.constexpr = 4 if storage.dtype.element_ty == tl.float32 else 2
        if FRAME_BYTES % (V * STATE_BYTES) == 0:
            row = state_pointer(storage, frames, slot, layer, head, rows * V,
                                HEADS, HEAD_BYTES, FRAME_BYTES, FRAMES_PER_SLOT)
            return row[:, None] + cols[None, :]
        return state_pointer(storage, frames, slot, layer, head, rows[:, None] * V + cols[None, :],
                             HEADS, HEAD_BYTES, FRAME_BYTES, FRAMES_PER_SLOT)
