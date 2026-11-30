from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import multiprocessing as mp

import torch

from logssms.utils import align_ceil, init_logger
from logssms.cache.base import BaseCacheManager, CacheResources
from logssms.cache.marconi.layout import HybridBlockLayout
from logssms.cache.marconi.block_pool import HybridBlockPool
from logssms.cache.marconi.metadata import MarconiCacheMetadata
from logssms.cache.factory import BaseCacheFactory, CachePlan, SUPPORTED_CACHE_FACTORIES
from logssms.cache.marconi.prefix_cache import (
    MarconiCost,
    MarconiHandle,
    MarconiPrefixCache,
    common_prefix,
    tune_marconi,
)


logger = init_logger(__name__)


def marconi_layout(config):
    model = config.model_config
    if not model.is_hybrid:
        raise ValueError("Marconi requires a hybrid model")
    spec = model.make_linear_cache_spec(config.tp_info.size)
    state_dtype = getattr(config, "state_dtype", config.dtype)
    return HybridBlockLayout.make(
        model.num_attention_layers, spec,
        max(1, model.num_kv_heads // config.tp_info.size), model.head_dim,
        config.cache_config.block_size,
        itemsize=config.dtype.itemsize,
        state_itemsize=state_dtype.itemsize,
    )


def marconi_cost(config, layout):
    model, tp = config.model_config, config.tp_info.size
    spec = model.make_linear_cache_spec(tp)
    d, q, kv = model.hidden_size, model.num_qo_heads * model.head_dim, model.num_kv_heads * model.head_dim
    intermediate = model.intermediate_size
    if model.is_moe:
        intermediate = model.num_experts_per_tok * model.moe_intermediate_size + model.shared_expert_intermediate_size
    mlp = 6 * d * intermediate * model.num_layers
    attn_projection = 2 * d * (2 * q + 2 * kv) * model.num_attention_layers
    conv_dim, history = spec.conv_shape
    heads, rows, columns = spec.state_shape
    # Per-rank recurrent storage describes both GDN and Mamba2 dimensions.
    projection = 2 * d * (conv_dim + heads * columns) * tp
    recurrent = (8 if spec.recurrent_type == "gdn" else 6) * heads * rows * columns * tp
    linear = spec.num_layers * (projection + recurrent + 2 * conv_dim * (history + 1) * tp)
    block_bytes = layout.block_bytes(config.dtype.itemsize)
    return MarconiCost(
        (mlp + attn_projection + linear) / tp,
        2 * q * model.num_attention_layers / tp,
        layout.state_blocks * block_bytes,
        block_bytes // layout.block_size,
    )


@dataclass(frozen=True)
class MarconiCachePlan(CachePlan):
    layout: HybridBlockLayout
    num_blocks: int
    metadata_bytes: int


@dataclass
class MarconiRequest:
    handle: MarconiHandle
    prompt: tuple[int, ...]
    states: tuple[int, int]
    pages: list[int]
    branch_state: int | None = None
    branch: int = 0
    checkpoints: dict[int, int] = field(default_factory=dict)
    published: set[int] = field(default_factory=set)
    planned: bool = False
    computed_end: int = 0

    def state_at(self, end: int, page_size: int) -> int:
        return self.states[((end - 1) // page_size) % 2]


class MarconiCacheManager(BaseCacheManager):
    def __init__(self, resources, config, plan):
        self.pool = resources.kv_pool
        self.plan = plan
        self.config = config
        self.cost = marconi_cost(config, plan.layout)
        tree = MarconiPrefixCache(self.pool.device, plan.layout.block_size, self.cost, pool=self.pool)
        super().__init__(plan.layout.block_size, resources, prefix_cache=tree)
        self.tree = tree
        self.requests: dict[int, MarconiRequest] = {}
        self.completed = 0
        self.tune_snapshot = None
        self.tune_history = []
        self.tune_remaining = 0
        self.tune_future = None
        self.tune_executor = None
        self.tune_results = None
        self.tree.on_first_eviction = self._start_bootstrap
        self._deferred = None

    def _start_bootstrap(self):
        self.tune_snapshot = self.tree.snapshot()
        self.tune_remaining = max(1, self.completed) * self.config.cache_config.bootstrap_multiplier

    def _record_history(self, prompt, sequence):
        self.completed += 1
        if self.tune_remaining <= 0:
            return
        self.tune_history.append((prompt, sequence))
        self.tune_remaining -= 1
        if self.tune_remaining == 0 and self.config.tp_info.rank == 0:
            self.tune_executor = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            self.tune_future = self.tune_executor.submit(
                tune_marconi, self.tune_snapshot, self.tune_history, self.page_size,
                self.cost, (self.plan.num_blocks - 1 - self.plan.layout.state_blocks) * self.plan.layout.block_bytes(self.pool.dtype.itemsize),
            )
            self.tune_history = []
            self.tune_snapshot = None

    def _poll_tuning(self):
        if not self.tree.evicted or self.tune_remaining > 0 or self.tune_results is not None:
            return
        alpha = -1.0
        if self.config.tp_info.rank == 0 and self.tune_future is not None and self.tune_future.done():
            alpha, self.tune_results = self.tune_future.result()
            self.tune_executor.shutdown(wait=False)
        if self.config.tp_info.size > 1:
            packet = torch.tensor([alpha], dtype=torch.float64)
            torch.distributed.broadcast(packet, src=0)
            alpha = packet.item()
        if alpha >= 0:
            self.tree.alpha = alpha
            self.tune_history = []
            self.tune_snapshot = None
            if self.tune_results is None:
                self.tune_results = []
            logger.info(f"Marconi selected eviction alpha={alpha:.1f}")

    @property
    def available_size(self):
        return len(self.pool.allocator.free) + self.tree.reclaimable_blocks()

    def _reservation_size(self, token_len, *, handle=None, table_idx=None):
        state_blocks = self.plan.layout.state_blocks
        entry = self.requests.get(table_idx)
        if entry is None:
            offset = 0 if handle is None else handle.cached_len % self.page_size
            return (token_len + offset + self.page_size - 1) // self.page_size + 3 * state_blocks
        return (token_len + self.page_size - 1) // self.page_size

    def _can_allocate(self, count, states=0):
        layout = self.plan.layout
        return len(self.pool.allocator.free) >= count and self.pool.allocator.can_allocate_groups(
            states * layout.state_groups, layout.state_blocks_per_group,
        )

    def _try_pin_prefill(self, total_len, handle, request_len=None):
        if total_len > self.admission_capacity:
            return False
        self.lock(handle)
        if total_len > self.admission_capacity:
            self.unlock(handle)
            return False
        while not self._can_allocate(3 * self.plan.layout.state_blocks, states=3):
            if not self.tree.evict_one():
                self.unlock(handle)
                return False
        return True

    def match_req(self, req):
        match = self.tree.match_prefix(req.input_ids[:-1])
        return match._replace(cuda_handle=replace(match.cuda_handle, input_tokens=tuple(req.input_ids.tolist())))

    def plan_prefill_chunk(self, remain_len, token_budget):
        return remain_len if remain_len <= token_budget else token_budget // 64 * 64

    def _ensure_free(self, count, *, states=0):
        while not self._can_allocate(count, states):
            if not self.tree.evict_one():
                raise RuntimeError(f"Marconi reservation exhausted: need={count}, free={len(self.pool.allocator.free)}")

    def init_with_handle(self, table_idx, handle):
        assert handle.cached_len % self.page_size == 0
        self._ensure_free(3 * self.plan.layout.state_blocks, states=3)
        states = (self.pool.allocate_state(), self.pool.allocate_state())
        branch_state = self.pool.allocate_state()
        pages = list(dict.fromkeys(x // self.page_size for x in handle.node.locations))
        self.pool.allocator.retain(pages)
        entry = MarconiRequest(handle, handle.input_tokens, states, pages,
                               branch_state=branch_state, branch=handle.branch_end,
                               computed_end=handle.cached_len)
        if handle.cached_len:
            self.pool.copy_state(handle.node.state, entry.state_at(handle.cached_len, self.page_size))
            self.tree.touch(handle.node)
        self.requests[table_idx] = entry
        row = self.state_table[table_idx]
        slots = torch.tensor(states, dtype=row.dtype, device=row.device)
        page_parity = torch.arange(row.numel(), device=row.device) // self.page_size % 2
        row.copy_(slots[page_parity])
        self._write_pages(table_idx, pages, 0)

    def _write_pages(self, table_idx, pages, start):
        if not pages:
            return
        end = min((start + len(pages)) * self.page_size, self.page_table.shape[1])
        values = (torch.tensor(pages, device=self.device, dtype=torch.int32)[:, None] * self.page_size
                  + torch.arange(self.page_size, device=self.device, dtype=torch.int32)).flatten()
        self.page_table[table_idx, start * self.page_size:end].copy_(values[:end - start * self.page_size])

    def allocate(self, reqs, *, phase=None):
        if phase == "prefill":
            self._poll_tuning()
            previous = []
            for req in reqs:
                entry = self.requests[req.table_idx]
                if not entry.planned:
                    matched = max([entry.branch, *[common_prefix(entry.prompt, p) for p in previous]])
                    branch = matched // self.page_size * self.page_size
                    entry.branch = branch if branch > entry.handle.cached_len else 0
                    entry.planned = True
                    if not entry.branch:
                        self.pool.release_state(entry.branch_state)
                        entry.branch_state = None
                previous.append(entry.prompt)
        for req in reqs:
            entry = self.requests[req.table_idx]
            n_pages = (req.device_len + self.page_size - 1) // self.page_size
            needed = max(0, n_pages - len(entry.pages))
            write_branch = req.cached_len < entry.branch <= req.device_len and entry.branch not in entry.checkpoints
            self._ensure_free(needed)
            if needed:
                pages = self.pool.allocator.allocate(needed)
                self._write_pages(req.table_idx, pages, len(entry.pages))
                entry.pages.extend(pages)
            if write_branch:
                assert entry.branch_state is not None
                entry.checkpoints[entry.branch] = entry.branch_state
                entry.branch_state = None
            entry.computed_end = req.device_len

    def prepare_batch(self, batch):
        if not batch.is_prefill:
            return
        batch.cache_metadata = MarconiCacheMetadata()
        writes = []
        for req in batch.reqs:
            entry = self.requests[req.table_idx]
            targets = [(end - req.cached_len, slot) for end, slot in entry.checkpoints.items()
                       if req.cached_len < end < req.device_len]
            boundary = req.device_len // self.page_size * self.page_size
            if req.cached_len < boundary < req.device_len:
                targets.append((boundary - req.cached_len, entry.state_at(boundary, self.page_size)))
            output_slot = entry.state_at(req.device_len, self.page_size)
            targets.append((req.extend_len, output_slot))
            if req.device_len in entry.checkpoints:
                batch.cache_metadata.checkpoint_copies.append((output_slot, entry.checkpoints[req.device_len]))
            if boundary in entry.checkpoints and req.cached_len < boundary < req.device_len:
                targets.remove((boundary - req.cached_len, entry.checkpoints[boundary]))
                batch.cache_metadata.checkpoint_copies.append(
                    (entry.state_at(boundary, self.page_size), entry.checkpoints[boundary])
                )
            writes.append(sorted(targets))
        batch.cache_metadata.checkpoint_writes = writes

    def after_forward(self, batch):
        parts = batch.mixed_parts if batch.is_mixed else (batch,)
        for part in parts:
            if not isinstance(part.cache_metadata, MarconiCacheMetadata):
                continue
            for source, target in part.cache_metadata.checkpoint_copies:
                self.pool.copy_state(source, target)

    def shutdown(self):
        if self.tune_executor is not None:
            self.tune_executor.shutdown(wait=True, cancel_futures=True)

    def _locations(self, entry, length):
        return tuple(entry.pages[i // self.page_size] * self.page_size + i % self.page_size for i in range(length))

    def cache_req(self, req, *, finished):
        entry = self.requests[req.table_idx]
        end = min(entry.computed_end, len(req.input_ids))
        tokens = tuple(req.input_ids[:end].tolist())
        for position, slot in entry.checkpoints.items():
            if position > end or position in entry.published:
                continue
            self.tree.insert(tokens[:position], self._locations(entry, position), slot)
            entry.published.add(position)
        if not finished:
            return
        boundary = entry.computed_end // self.page_size * self.page_size
        if 0 < boundary <= end:
            self.tree.insert(tokens[:boundary], self._locations(entry, boundary),
                             entry.state_at(boundary, self.page_size))
            self.record_cached_session(req, boundary)
        if end == entry.computed_end and end > 0:
            self._record_history(entry.prompt, tokens)
        self.unlock(entry.handle)
        del self.requests[req.table_idx]
        def release():
            self.pool.allocator.release(entry.pages)
            for slot in entry.states:
                self.pool.release_state(slot)
            if entry.branch_state is not None:
                self.pool.release_state(entry.branch_state)
            for slot in entry.checkpoints.values():
                self.pool.release_state(slot)
        if self._deferred is not None:
            self._deferred.append(release)
        else:
            release()

    def free_to_cached(self, req):
        # Completion is fenced by the scheduler; the tail state follows the last submitted forward.
        return None

    def commit_speculative(self, req, C, num_sampled):
        raise NotImplementedError("Marconi speculative decoding is not supported")

    @contextmanager
    def lazy_free_region(self):
        assert self._deferred is None
        self._deferred = []
        try:
            yield
        finally:
            callbacks, self._deferred = self._deferred, None
            for callback in callbacks:
                callback()

    def check_integrity(self):
        self.tree.check_integrity()
        allocator = self.pool.allocator
        assert len(set(allocator.free)) == len(allocator.free)
        assert all(allocator.refs[b] == 0 for b in allocator.free)
        assert sum(ref == 0 for ref in allocator.refs) == len(allocator.free)
        assert {b for begin, end in allocator.intervals for b in range(begin, end)} == allocator.free

    def profile_result(self):
        result = super().profile_result()
        if result is not None:
            result.update(alpha=self.tree.alpha, checkpoints=sum(n.state is not None for n in self.tree.nodes),
                          free_blocks=len(self.pool.allocator.free), total_blocks=self.plan.num_blocks,
                          eviction=dict(self.tree.stats), tuning_complete=self.tune_results is not None)
        return result


class MarconiCacheFactory(BaseCacheFactory):
    def plan(self, config, available_memory, speculator_reserve):
        if speculator_reserve is not None:
            raise ValueError("Marconi supports autoregressive decoding only")
        layout = marconi_layout(config)
        max_len = align_ceil(config.max_seq_len, 64)
        table_bytes = (config.max_running_req + 1) * max_len * 8
        block_bytes = layout.block_bytes(config.dtype.itemsize)
        blocks = (available_memory - table_bytes) // (block_bytes + 8 * layout.state_groups)
        if config.num_page_override is not None:
            blocks = min(blocks, config.num_page_override)
        if blocks < 4 * layout.state_blocks + 2:
            raise ValueError("Insufficient cache budget for Marconi shared blocks")
        return MarconiCachePlan(blocks, blocks * layout.block_size, config.max_seq_len, max_len,
                                layout, blocks, table_bytes + blocks * 8 * layout.state_groups)

    def allocate(self, config, plan, device, dtype):
        state_dtype = getattr(config, "state_dtype", dtype)
        pool = HybridBlockPool(plan.layout, plan.num_blocks, device, dtype, state_dtype=state_dtype)
        dummy_page, = pool.allocator.allocate(1)
        dummy_state = pool.allocate_state()
        pool.zero_state(dummy_state)
        shape = (config.max_running_req + 1, plan.aligned_max_seq_len)
        pages = torch.zeros(shape, device=device, dtype=torch.int32)
        pages[-1] = dummy_page * plan.layout.block_size + torch.arange(shape[1], device=device) % plan.layout.block_size
        states = torch.full(shape, dummy_state, device=device, dtype=torch.int32)
        return CacheResources(pool, pages, pool, states, None)

    def make_manager(self, config, plan, resources):
        return MarconiCacheManager(resources, config, plan)


SUPPORTED_CACHE_FACTORIES.register("marconi")(MarconiCacheFactory())
