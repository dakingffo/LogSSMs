from __future__ import annotations

from collections.abc import Sequence
from math import gcd
from time import perf_counter_ns

import torch

from logssms.cache.logstate.allocator import LogStateAllocator, RetiredResources
from logssms.cache.logstate.layout import LogStateSlotLayout
from logssms.kernel.linear_attention import SUPPORTED_LOG_STATE_KERNELS
from logssms.utils.torch_utils import make_device_vectors, stage_cpu_to_device


_DESCRIPTOR_RING_CAPACITY = 256
_PRESSURE_WORK_SLOTS = 4


def extra_pressure_work_slots(num_frames: int, dummy_frames: int, work_frames: int) -> int:
    return _PRESSURE_WORK_SLOTS - 1 if (num_frames - dummy_frames) >= max(128, 32 * work_frames) else 0


class MHALogStatePool:
    def __init__(
        self, *, num_frames: int, page_size: int, granularity: int,
        num_attention_layers: int, num_kv_heads: int, head_dim: int,
        num_linear_layers: int, num_key_heads: int, num_value_heads: int,
        head_k_dim: int, head_v_dim: int, conv_dim: int, state_len: int,
        device: torch.device, dtype: torch.dtype, recurrent_type: str = "gdn",
        state_dtype: torch.dtype | None = None, frame_bytes: int | None = None,
    ) -> None:
        resolved_state_dtype = dtype if state_dtype is None else state_dtype
        layout = LogStateSlotLayout(
            page_size=page_size, granularity=granularity,
            num_linear_layers=num_linear_layers, num_key_heads=num_key_heads,
            num_value_heads=num_value_heads, head_k_dim=head_k_dim, head_v_dim=head_v_dim,
            conv_dim=conv_dim, state_len=state_len, dtype=dtype, state_dtype=resolved_state_dtype,
        )
        kv_page_bytes = 2 * num_attention_layers * page_size * num_kv_heads * head_dim * dtype.itemsize
        if frame_bytes is None:
            frame_bytes = layout.select_frame_bytes(kv_page_bytes, recurrent_type)
        assert kv_page_bytes % frame_bytes == 0
        self.segmented_kv = kv_page_bytes != frame_bytes
        head_payload_bytes = layout.head_payload_bytes(frame_bytes)
        allocator = LogStateAllocator(
            num_frames=num_frames, frame_bytes=frame_bytes,
            payload_bytes=num_linear_layers * num_value_heads * head_payload_bytes,
            conv_snapshot_bytes=layout.conv_state_bytes // layout.num_granules,
            decay_bytes=layout.log_decay_bytes, num_granules=layout.num_granules,
            log_payload_bytes=layout.log_payload_bytes, kv_frames_per_page=kv_page_bytes // frame_bytes,
        )
        self.layout, self.kernels, self.allocator = layout, SUPPORTED_LOG_STATE_KERNELS[recurrent_type], allocator
        self.recurrent_type = recurrent_type
        self.shared_keys = num_key_heads < num_value_heads
        self._dtype, self._state_dtype, self.page_size, self.kv_page_size = (
            dtype, resolved_state_dtype, page_size, granularity
        )
        self.frame_bytes, self.head_payload_bytes = frame_bytes, head_payload_bytes
        self._k_heads, self._head_dim, self._num_value_heads = num_kv_heads, head_dim, num_value_heads

        work_frames = allocator.payload_frames + allocator.conv_frames
        self._extra_pressure_slots = extra_pressure_work_slots(
            num_frames, allocator.required_frames(1, 1, 2), work_frames,
        )
        # Keep temporary construction outputs outside the cache's frame and descriptor budgets.
        scratch_frames = self._extra_pressure_slots * work_frames
        self.storage = torch.empty((num_frames + scratch_frames, frame_bytes), dtype=torch.uint8, device=device)
        self._device = self.storage.device
        slots = allocator.descriptor_slots + self._extra_pressure_slots
        self.payload_frame_table = torch.full((slots, allocator.descriptor_frames), -1, dtype=torch.int32, device=device)
        self.conv_frame_table = torch.full((slots, layout.num_granules, allocator.conv_frames), -1, dtype=torch.int32, device=device)
        self.decay_frame_table = torch.full((slots, 2 + allocator.decay_full_frames), -1, dtype=torch.int32, device=device)
        if self.segmented_kv:
            self.kv_frame_table = torch.full((allocator.kv_page_capacity, allocator.kv_frames_per_page),
                                             -1, dtype=torch.int32, device=device)

        layer_bytes = 2 * granularity * num_kv_heads * head_dim * dtype.itemsize
        k_bytes = granularity * num_kv_heads * head_dim * dtype.itemsize
        self._num_attention_layers = num_attention_layers
        self.attention_page_size = self.kv_page_size
        if not self.segmented_kv:
            assert frame_bytes // layout.num_granules == layer_bytes * num_attention_layers
            self._k_buffer = [self._kv_view(l * layer_bytes) for l in range(num_attention_layers)]
            self._v_buffer = [self._kv_view(l * layer_bytes + k_bytes) for l in range(num_attention_layers)]
        else:
            self._init_segmented_kv(granularity)

        is_cuda = self._device.type == "cuda"
        self._maint_stream = torch.cuda.Stream(device=self._device) if is_cuda else None
        self._maint_input_ready = torch.cuda.Event() if is_cuda else None
        self._maint_done = torch.cuda.Event() if is_cuda else None
        self._desc_ring: list[list[object]] = [
            [None, None, torch.cuda.Event(), False] for _ in range(_DESCRIPTOR_RING_CAPACITY)
        ] if is_cuda else []
        self._rel_ring: list[list[object]] = [
            [None, None, torch.cuda.Event(), False] for _ in range(_DESCRIPTOR_RING_CAPACITY)
        ] if is_cuda else []
        self._desc_ring_idx = self._rel_ring_idx = 0

    @property
    def device(self) -> torch.device: return self._device
    @property
    def dtype(self) -> torch.dtype: return self._dtype
    @property
    def state_dtype(self) -> torch.dtype: return self._state_dtype
    @property
    def num_layers(self) -> int: return self._num_attention_layers
    def k_cache(self, layer: int) -> torch.Tensor: return self._k_buffer[layer]
    def v_cache(self, layer: int) -> torch.Tensor: return self._v_buffer[layer]

    def _kv_view(self, byte_offset: int) -> torch.Tensor:
        sz = self.dtype.itemsize
        return torch.as_strided(
            self.storage.view(self.dtype),
            size=(self.allocator.num_frames * self.layout.num_granules, self.kv_page_size, self._k_heads, self._head_dim),
            stride=(self.frame_bytes // self.layout.num_granules // sz, self._k_heads * self._head_dim, self._head_dim, 1),
            storage_offset=byte_offset // sz,
        )

    def _init_segmented_kv(self, granularity: int) -> None:
        token_bytes = 2 * self._k_heads * self._head_dim * self.dtype.itemsize
        stripe_bytes = gcd(self.frame_bytes, granularity * token_bytes)
        if stripe_bytes % token_bytes:
            raise ValueError("A physical frame must hold a whole attention KV token")
        self.attention_page_size = stripe_bytes // token_bytes
        self.kv_stripes_per_frame = self.frame_bytes // stripe_bytes
        self.kv_stripes_per_layer = granularity // self.attention_page_size
        row = self._k_heads * self._head_dim
        stripe_elems = stripe_bytes // self.dtype.itemsize
        storage = self.storage.view(self.dtype)
        # Layers whose whole KV slice shares a frame use the same index row.
        if self.kv_stripes_per_layer == 1:
            self.kv_layers_per_index_row = self.kv_stripes_per_frame
            shape = (self.allocator.num_frames, self.attention_page_size, self._k_heads, self._head_dim)
            strides = (self.frame_bytes // self.dtype.itemsize, row, self._head_dim, 1)
            offsets = [layer % self.kv_stripes_per_frame * stripe_elems for layer in range(self.num_layers)]
            self._k_buffer = [torch.as_strided(storage, shape, strides, off) for off in offsets]
            self._v_buffer = [torch.as_strided(storage, shape, strides, off + stripe_elems // 2) for off in offsets]
        else:
            self.kv_layers_per_index_row = 1
            shape = (self.allocator.num_frames * self.kv_stripes_per_frame, self.attention_page_size,
                     self._k_heads, self._head_dim)
            strides = (stripe_elems, row, self._head_dim, 1)
            k = torch.as_strided(storage, shape, strides)
            v = torch.as_strided(storage, shape, strides, storage_offset=stripe_elems // 2)
            self._k_buffer = [k] * self.num_layers
            self._v_buffer = [v] * self.num_layers
        self.kv_index_rows = (self.num_layers + self.kv_layers_per_index_row - 1) // self.kv_layers_per_index_row

    def write_kv_descriptors(self, pages: torch.Tensor, frames: torch.Tensor) -> None:
        if pages.numel():
            self.kv_frame_table.index_copy_(0, stage_cpu_to_device(pages, self.device, dtype=torch.int64),
                                            stage_cpu_to_device(frames, self.device))

    def project_kv_indices(self, indices: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        from logssms.kernel.metadata import project_kv_indices
        if output is None:
            output = torch.empty((self.kv_index_rows, indices.numel()), dtype=torch.int32, device=self.device)
        project_kv_indices(indices, self.kv_frame_table, output,
                           self.kv_stripes_per_layer, self.kv_stripes_per_frame)
        return output

    def store_kv(self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int) -> None:
        if self.segmented_kv:
            logical = (out_loc // self.attention_page_size).long()
            stripe = layer_id * self.kv_stripes_per_layer + logical % self.kv_stripes_per_layer
            frame = self.kv_frame_table[logical // self.kv_stripes_per_layer, stripe // self.kv_stripes_per_frame].long()
            pages = frame if self.kv_stripes_per_layer == 1 else (
                frame * self.kv_stripes_per_frame + stripe % self.kv_stripes_per_frame
            )
            offsets = (out_loc % self.attention_page_size).long()
        else:
            pages = torch.div(out_loc, self.kv_page_size, rounding_mode="floor").long()
            offsets = (out_loc % self.kv_page_size).long()
        shape = (out_loc.numel(), self._k_heads, self._head_dim)
        self._k_buffer[layer_id][pages, offsets] = k.reshape(shape)
        self._v_buffer[layer_id][pages, offsets] = v.reshape(shape)

    def conv_view(self, slot: int, granule: int) -> torch.Tensor:
        rec = self.allocator.slot(slot)
        if rec.kind == "work":
            assert granule == 0
            idx = 0
        elif rec.kind == "checkpoint":
            assert granule == self.layout.num_granules - 1
            idx = 0
        else:
            assert 0 <= granule < self.layout.num_granules
            idx = granule
        frames = rec.conv[idx]
        if len(frames) != 1:
            raise ValueError("The convolution snapshot spans multiple frames")
        size = self.layout.conv_state_bytes // self.layout.num_granules
        return self.storage[frames[0], :size].view(self.dtype).view(
            self.layout.num_linear_layers, self.layout.conv_dim, self.layout.state_len,
        )

    def _state_indices(self, slots: torch.Tensor, layer: int) -> torch.Tensor:
        slots = slots.to(torch.int64)
        heads = torch.arange(self.layout.num_value_heads, dtype=torch.int64, device=self.device)
        offs = torch.arange(self.layout.head_k_dim * self.layout.head_v_dim, dtype=torch.int64, device=self.device)
        itemsize = self.state_dtype.itemsize
        fe = self.frame_bytes // itemsize
        if self.head_payload_bytes <= self.frame_bytes:
            logical = (layer * self.layout.num_value_heads + heads) * self.head_payload_bytes
            frames = self.payload_frame_table[slots[:, None], (logical // self.frame_bytes)[None, :]].to(torch.int64)
            return (frames * fe + (logical % self.frame_bytes)[None, :] // itemsize)[:, :, None] + offs
        logical = (layer * self.layout.num_value_heads + heads[:, None]) * self.head_payload_bytes + offs[None, :] * itemsize
        frames = self.payload_frame_table[slots[:, None, None], logical[None, :, :] // self.frame_bytes].long()
        return frames * fe + logical[None, :, :] % self.frame_bytes // itemsize

    def read_states(self, slots: torch.Tensor, layer: int) -> torch.Tensor:
        return self.storage.view(self.state_dtype).flatten()[self._state_indices(slots, layer)].view(
            len(slots), self.layout.num_value_heads, self.layout.head_k_dim, self.layout.head_v_dim,
        )

    def write_states(self, slots: torch.Tensor, layer: int, values: torch.Tensor) -> None:
        assert values.shape == (len(slots), self.layout.num_value_heads, self.layout.head_k_dim, self.layout.head_v_dim)
        if self.device.type == "cuda":
            from logssms.kernel.linear_attention.masked_store import store_states
            store_states(self, slots.to(self.device, non_blocking=True), layer, values)
            return
        active = slots >= 0
        self.storage.view(self.state_dtype).flatten()[self._state_indices(slots[active], layer)] = values[active].to(self.state_dtype).flatten(2)

    def zero_state(self, slot: int) -> None:
        slots = torch.tensor([slot], dtype=torch.int64, device=self.device)
        vals = torch.zeros((1, self.layout.num_value_heads, self.layout.head_k_dim, self.layout.head_v_dim), dtype=self.state_dtype, device=self.device)
        for layer in range(self.layout.num_linear_layers):
            self.write_states(slots, layer, vals)

    def _conv_indices(self, slots: torch.Tensor, granules: torch.Tensor, layer: int) -> torch.Tensor:
        offs = torch.arange(self.layout.conv_dim * self.layout.state_len, dtype=torch.int64, device=self.device)
        fe = self.frame_bytes // self.dtype.itemsize
        if self.allocator.conv_frames == 1:
            frames = self.conv_frame_table[slots.to(torch.int64), granules.to(torch.int64), 0].to(torch.int64)
            return (frames * fe + layer * self.layout.conv_dim * self.layout.state_len)[:, None] + offs[None, :]
        logical = layer * self.layout.conv_dim * self.layout.state_len + offs
        frames = self.conv_frame_table[slots.long()[:, None], granules.long()[:, None], logical[None, :] // fe].long()
        return frames * fe + logical[None, :] % fe

    def read_conv(self, slots: torch.Tensor, granules: torch.Tensor, layer: int) -> torch.Tensor:
        return self.storage.view(self.dtype).flatten()[self._conv_indices(slots, granules, layer)].view(
            len(slots), self.layout.conv_dim, self.layout.state_len,
        )

    def write_conv(self, slots: torch.Tensor, granules: torch.Tensor, layer: int, values: torch.Tensor) -> None:
        assert values.shape == (len(slots), self.layout.conv_dim, self.layout.state_len)
        if self.device.type == "cuda":
            from logssms.kernel.linear_attention.masked_store import store_conv
            store_conv(self, slots.to(self.device, non_blocking=True), granules.to(self.device, non_blocking=True), layer, values)
            return
        active = slots >= 0
        self.storage.view(self.dtype).flatten()[self._conv_indices(slots[active], granules[active], layer)] = values[active].to(self.dtype).flatten(1)

    def copy_conv_snapshot(self, src_slot: int, src_granule: int, dst_slot: int, dst_granule: int = 0) -> None:
        if self.allocator.conv_frames == 1:
            self.conv_view(dst_slot, dst_granule).copy_(self.conv_view(src_slot, src_granule))
            return
        if self.device.type == "cuda":
            from logssms.kernel.linear_attention.conv_copy import copy_conv_snapshots
            copy_conv_snapshots(self, *make_device_vectors([[src_slot], [src_granule], [dst_slot], [dst_granule]], self.device))
            return
        for layer in range(self.layout.num_linear_layers):
            src = self.read_conv(torch.tensor([src_slot]), torch.tensor([src_granule]), layer)
            self.write_conv(torch.tensor([dst_slot]), torch.tensor([dst_granule]), layer, src)

    def zero_work_conv(self, slot: int) -> None:
        slots, grans = torch.tensor([slot], dtype=torch.int64, device=self.device), torch.zeros(1, dtype=torch.int64, device=self.device)
        vals = torch.zeros((1, self.layout.conv_dim, self.layout.state_len), dtype=self.dtype, device=self.device)
        for layer in range(self.layout.num_linear_layers):
            self.write_conv(slots, grans, layer, vals)

    def zero_decay_tail(self, frame: int, index: int) -> None:
        if frame >= 0:
            size = self.layout.log_decay_bytes - self.allocator.decay_full_frames * self.frame_bytes
            start = index * size
            self.storage[frame, start:start + size].zero_()

    def zero_work_slots(self, slots: Sequence[int]) -> None:
        frames: list[int] = []
        for slot in slots:
            rec = self.allocator.slot(slot)
            assert rec.kind == "work" and rec.decay is None
            frames.extend(rec.payload)
            for c in rec.conv:
                frames.extend(c)
        if frames:
            indices, = make_device_vectors([frames], self.device, dtype=torch.int64)
            self.storage.index_fill_(0, indices, 0)

    def _write_descriptors(self, slots: Sequence[int]) -> None:
        if slots:
            self.write_descriptors_packed(*self.allocator.pack_descriptors(list(slots)))

    def reserve_pressure_works(self) -> list[int]:
        if not self._extra_pressure_slots:
            return []
        slots = self.allocator.reserve_pressure_works(self._extra_pressure_slots)
        self._write_descriptors(slots)
        return slots

    def write_descriptors_packed(
        self, indices: torch.Tensor, payload: torch.Tensor, conv: torch.Tensor, decay: torch.Tensor,
    ) -> None:
        if not indices.numel():
            return
        if self.device.type == "cuda":
            from logssms.kernel.metadata import write_slot_descriptors
            if self._maint_stream is not None:
                n, p_n, c_n, d_n = indices.numel(), payload.numel(), conv.numel(), decay.numel()
                total = n + p_n + c_n + d_n
                buf = self._desc_ring[self._desc_ring_idx]
                self._desc_ring_idx = (self._desc_ring_idx + 1) % _DESCRIPTOR_RING_CAPACITY
                pin, dev, ev, recorded = buf
                if recorded and not ev.query():
                    ev.synchronize()
                if pin is None or pin.numel() < total:
                    cap = max(total, 4096)
                    with torch.inference_mode(False):
                        pin = torch.empty(cap, dtype=torch.int32, pin_memory=True)
                        dev = torch.empty(cap, dtype=torch.int32, device=self._device)
                    buf[0], buf[1] = pin, dev
                o1, o2, o3 = n, n + p_n, n + p_n + c_n
                pin[:o1].copy_(indices); pin[o1:o2].copy_(payload); pin[o2:o3].copy_(conv); pin[o3:total].copy_(decay)
                dev[:total].copy_(pin[:total], non_blocking=True)
                write_slot_descriptors(
                    dev[:o1], dev[o1:o2], dev[o2:o3], dev[o3:total],
                    self.payload_frame_table, self.conv_frame_table, self.decay_frame_table,
                )
                ev.record(torch.cuda.current_stream(self._device))
                buf[3] = True
                return
            write_slot_descriptors(
                indices.to(self.device, non_blocking=True), payload.to(self.device, non_blocking=True),
                conv.to(self.device, non_blocking=True), decay.to(self.device, non_blocking=True),
                self.payload_frame_table, self.conv_frame_table, self.decay_frame_table,
            )
            return
        n, idx_l = indices.numel(), indices.to(device=self.device, dtype=torch.int64)
        self.payload_frame_table.index_copy_(0, idx_l, payload.to(self.device).reshape(n, -1))
        self.conv_frame_table.index_copy_(0, idx_l, conv.to(self.device).reshape(n, self.layout.num_granules, self.allocator.conv_frames))
        self.decay_frame_table.index_copy_(0, idx_l, decay.to(self.device).reshape(n, self.decay_frame_table.shape[1]))

    def reserve(
        self, *, kv: int = 0, logs: int = 0, works: int = 0, timings: dict[str, float] | None = None,
    ) -> tuple[list[int], list[int], list[int]] | None:
        t0 = perf_counter_ns() if timings is not None else 0
        allocated = self.allocator.reserve(kv=kv, logs=logs, states=works)
        if timings is not None:
            t1 = perf_counter_ns(); timings["allocator_reserve_ms"] = (t1 - t0) / 1e6; t0 = t1
        if allocated is None:
            if timings is not None:
                timings["failed"] = 1
            return None
        if self.segmented_kv and allocated[0]:
            pages = allocated[0]
            self.write_kv_descriptors(torch.tensor(pages, dtype=torch.int32), self.allocator.pack_kv_pages(pages))
        self._write_descriptors(allocated[1] + allocated[2])
        if timings is not None:
            timings["descriptor_write_ms"] = (perf_counter_ns() - t0) / 1e6
            timings["descriptor_count"] = len(allocated[1]) + len(allocated[2])
        return allocated

    def copy_states(self, sources: Sequence[int], destinations: Sequence[int]) -> None:
        from logssms.kernel.linear_attention.logstate import copy_states
        copy_states(self, sources, destinations)

    def construct_checkpoint(
        self, base: int | None, logs: Sequence[tuple[int, int, int]], work: int,
        slots: tuple[int, ...], *, absorb: bool = False,
    ) -> None:
        self.construct_checkpoints_batch([(base, logs, slots, absorb)], work)

    def construct_checkpoints_batch(
        self, tasks: Sequence[tuple[int | None, Sequence[tuple[int, int, int]], tuple[int, ...], bool]],
        works: int | Sequence[int],
    ) -> None:
        if not tasks:
            return
        if isinstance(works, int):
            works = (works,)
        assert works and len(works) == len(set(works))

        def construct() -> list[RetiredResources]:
            retired = []
            for start in range(0, len(tasks), len(works)):
                chunk = tasks[start:start + len(works)]
                chains, groups, materialized_works = [], [], []
                absorb_works, absorb_bases, absorb_sources = [], [], []
                for (base, logs, slots, absorb), work in zip(chunk, works):
                    chains.append((base, logs, work))
                    if absorb:
                        assert base is not None
                        absorb_works.append(work)
                        absorb_bases.append(base)
                        absorb_sources.append(slots[-1])
                    else:
                        groups.append(slots)
                        materialized_works.append(work)
                self.kernels.restore(self, chains)
                if groups:
                    retired.extend(self._write_materialized_groups(groups, materialized_works))
                if absorb_works:
                    self.copy_states(absorb_works, absorb_bases)
                    if self.device.type == "cuda":
                        zeros = [0] * len(absorb_works)
                        self.kernels.copy_conv(self, *make_device_vectors(
                            [absorb_sources, zeros, absorb_bases, zeros], self.device,
                        ))
                    else:
                        for src, base in zip(absorb_sources, absorb_bases, strict=True):
                            self.copy_conv_snapshot(src, 0, base)
            return retired

        if self._maint_stream is None:
            retired = construct()
        else:
            scheduler_stream = torch.cuda.current_stream(self.device)
            self._maint_input_ready.record(scheduler_stream)
            self._maint_stream.wait_event(self._maint_input_ready)
            with torch.cuda.stream(self._maint_stream):
                retired = construct()
                self._maint_done.record(self._maint_stream)
            # Released frames can be reserved immediately. GPU reuse stays behind construction.
            scheduler_stream.wait_event(self._maint_done)

        for resources in retired:
            self.allocator.release_retirement(resources)

    def _write_materialized_groups(
        self, groups: Sequence[tuple[int, ...]], works: Sequence[int],
    ) -> list[RetiredResources]:
        retired = [self.allocator.materialize_group(slots) for slots in groups]
        destinations = [slots[-1] for slots in groups]
        self._write_descriptors(destinations)
        self.copy_states(works, destinations)
        return retired

    def materialize_groups(self, groups: Sequence[tuple[int, ...]], works: Sequence[int]) -> None:
        assert len(groups) == len(works)
        if groups:
            for retired in self._write_materialized_groups(groups, works):
                self.allocator.release_retirement(retired)

    def release_kv(self, frames: list[int] | tuple[int, ...]) -> None:
        self.allocator.release_kv(frames)

    def release_slots(self, slots: Sequence[int], timings: dict[str, float] | None = None) -> None:
        if not slots:
            return
        assert len(slots) == len(set(slots))
        t0 = perf_counter_ns() if timings is not None else 0
        self.allocator.release_slots(list(slots))
        if timings is not None:
            t1 = perf_counter_ns(); timings["allocator_release_ms"] = timings.get("allocator_release_ms", 0.0) + (t1 - t0) / 1e6; t0 = t1
        if self._maint_stream is not None:
            from logssms.kernel.metadata import write_slot_descriptors
            n = len(slots)
            buf = self._rel_ring[self._rel_ring_idx]
            self._rel_ring_idx = (self._rel_ring_idx + 1) % _DESCRIPTOR_RING_CAPACITY
            pin, dev, ev, recorded = buf
            if recorded and not ev.query():
                ev.synchronize()
            if pin is None or pin.numel() < n:
                cap = max(n, 1024)
                with torch.inference_mode(False):
                    pin = torch.empty(cap, dtype=torch.int64, pin_memory=True)
                    dev = torch.empty(cap, dtype=torch.int64, device=self._device)
                buf[0], buf[1] = pin, dev
            pin[:n].copy_(torch.tensor(slots, dtype=torch.int64))
            dev[:n].copy_(pin[:n], non_blocking=True)
            write_slot_descriptors(dev[:n], None, None, None, self.payload_frame_table, self.conv_frame_table, self.decay_frame_table)
            ev.record(torch.cuda.current_stream(self._device))
            buf[3] = True
        elif self.device.type == "cuda":
            from logssms.kernel.metadata import write_slot_descriptors
            write_slot_descriptors(make_device_vectors([slots], self.device, dtype=torch.int64)[0], None, None, None,
                                   self.payload_frame_table, self.conv_frame_table, self.decay_frame_table)
        else:
            idx, = make_device_vectors([slots], self.device, dtype=torch.int64)
            self.payload_frame_table.index_fill_(0, idx, -1)
            self.conv_frame_table.index_fill_(0, idx, -1)
            self.decay_frame_table.index_fill_(0, idx, -1)
        if timings is not None:
            timings["descriptor_clear_ms"] = timings.get("descriptor_clear_ms", 0.0) + (perf_counter_ns() - t0) / 1e6
