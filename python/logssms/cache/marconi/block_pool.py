from __future__ import annotations

from collections import deque
from dataclasses import replace
from math import prod

import torch

from .allocator import BlockAllocator
from .layout import HybridBlockLayout


class HybridBlockPool:
    def __init__(self, layout: HybridBlockLayout, num_blocks: int, device, dtype, state_dtype=None):
        self.layout = layout
        self.allocator = BlockAllocator(num_blocks)
        resolved_state_dtype = dtype if state_dtype is None else state_dtype
        self._device, self._dtype, self._state_dtype = torch.device(device), dtype, resolved_state_dtype
        self.kv_page_size = layout.block_size
        layer_bytes = layout.layer_elements * dtype.itemsize
        assert layer_bytes % resolved_state_dtype.itemsize == 0
        state_bytes = prod(layout.state_shape) * resolved_state_dtype.itemsize
        assert state_bytes % dtype.itemsize == 0
        self.storage = torch.empty(
            layout.layers_per_group, num_blocks, layer_bytes,
            device=device, dtype=torch.uint8,
        )
        self.num_blocks = num_blocks
        if num_blocks < layout.state_blocks:
            raise ValueError("Insufficient blocks for a complete State")
        self.state_blocks: dict[int, tuple[int, ...]] = {}
        self.state_refs: dict[int, int] = {}
        self._reclaimable_state_refs: dict[int, int] = {}
        self._state_ids = deque(range(num_blocks))
        self.group_table = torch.zeros(num_blocks, layout.state_groups, device=device, dtype=torch.int64)

        state_storage = self.storage.view(resolved_state_dtype)
        state_lane_stride, state_block_stride, _ = state_storage.stride()
        conv_storage = self.storage.view(dtype)
        conv_lane_stride, conv_block_stride, _ = conv_storage.stride()
        state_starts = num_blocks - layout.state_blocks_per_group + 1
        self.recurrent_state = state_storage.as_strided(
            (state_starts, layout.layers_per_group, *layout.state_shape),
            (state_block_stride, state_lane_stride, layout.state_shape[1] * layout.state_shape[2],
             layout.state_shape[2], 1),
        )
        self.conv_state = conv_storage.as_strided(
            (state_starts, layout.layers_per_group, *layout.conv_shape),
            (conv_block_stride, conv_lane_stride, layout.conv_shape[1], 1),
            storage_offset=state_bytes // dtype.itemsize,
        )

    @property
    def device(self):
        return self._device

    @property
    def dtype(self):
        return self._dtype

    @property
    def state_dtype(self):
        return self._state_dtype

    @property
    def num_layers(self):
        return self.layout.layers_per_group

    def k_cache(self, index):
        l = self.layout
        half_bytes = (l.layer_elements // 2) * self._dtype.itemsize
        return self.storage[index, :, :half_bytes].view(self._dtype).view(
            self.num_blocks, l.block_size, l.kv_heads, l.head_dim)

    def v_cache(self, index):
        l = self.layout
        half_bytes = (l.layer_elements // 2) * self._dtype.itemsize
        return self.storage[index, :, half_bytes:].view(self._dtype).view(
            self.num_blocks, l.block_size, l.kv_heads, l.head_dim)

    def store_kv(self, k, v, out_loc, layer_id):
        # Rotary attention writes through the ordinary fused paged store.
        pages, offsets = out_loc // self.kv_page_size, out_loc % self.kv_page_size
        self.k_cache(layer_id)[pages, offsets] = k
        self.v_cache(layer_id)[pages, offsets] = v

    def allocate_state(self) -> int:
        width = self.layout.state_blocks_per_group
        blocks = self.allocator.allocate_groups(self.layout.state_groups, width)
        slot = self._state_ids.popleft()
        self.state_blocks[slot] = blocks
        self.state_refs[slot] = 1
        self.group_table[slot] = torch.tensor(blocks[::width], device=self.device)
        return slot

    def _change_state_refs(self, slot, refs_delta, reclaimable_delta):
        before = self.state_refs[slot]
        eligible = self._reclaimable_state_refs.get(slot, 0)
        after = before + refs_delta
        new_eligible = eligible + reclaimable_delta
        assert 0 <= new_eligible <= after
        if new_eligible:
            self._reclaimable_state_refs[slot] = new_eligible
        elif eligible:
            del self._reclaimable_state_refs[slot]

        was_reclaimable = before == eligible == 1
        if after == 0:
            self.allocator.release(self.state_blocks.pop(slot), reclaimable=was_reclaimable)
            del self.state_refs[slot]
            self._state_ids.append(slot)
            return

        self.state_refs[slot] = after
        reclaimable = after == new_eligible == 1
        if reclaimable != was_reclaimable:
            self.allocator.set_reclaimable(self.state_blocks[slot], reclaimable)

    def retain_state(self, slot, *, reclaimable=False):
        self._change_state_refs(slot, 1, int(reclaimable))

    def set_state_reclaimable(self, slot, reclaimable):
        self._change_state_refs(slot, 0, 1 if reclaimable else -1)

    def release_state(self, slot, *, reclaimable=False):
        self._change_state_refs(slot, -1, -int(reclaimable))

    def copy_state(self, source, target):
        width = self.layout.state_blocks_per_group
        for src, dst in zip(self.state_blocks[source][::width], self.state_blocks[target][::width]):
            self.recurrent_state[dst].copy_(self.recurrent_state[src])
            self.conv_state[dst].copy_(self.conv_state[src])

    def zero_state(self, slot):
        for block in self.state_blocks[slot][::self.layout.state_blocks_per_group]:
            self.recurrent_state[block].zero_()
            self.conv_state[block].zero_()

    def map_metadata(self, metadata, layer):
        group, lane = divmod(layer, self.layout.layers_per_group)
        def mapped(value):
            if value is None:
                return None
            result = self.group_table[:, group][value.clamp_min(0).long()]
            return torch.where(value >= 0, result, -1)
        names = ("read_slots", "write_slots", "baseline_slots", "checkpoint_slots",
                 "chunk_write_slots", "conv_token_slots")
        return replace(metadata, **{name: mapped(getattr(metadata, name)) for name in names}), lane
