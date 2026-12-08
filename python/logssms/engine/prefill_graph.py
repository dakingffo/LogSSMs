from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch

from logssms.cache.logstate.metadata import LogStateCacheMetadata
from logssms.core import Batch
from logssms.kernel.metadata import copy_metadata, make_batch_mapping
from logssms.layers.linear_attention_backend.mixed import MixedLinearCopyPlan, prepare_prefill_linear_metadata
from logssms.utils import init_logger
from logssms.utils.batch import BatchIndices
from logssms.utils.mixed import (
    PREFILL_GRAPH_MAX_TOKENS, PREFILL_HYBRID_PARTITION_MAX_TOKENS,
    full_prefill_buckets, select_prefill_partition,
)


logger = init_logger(__name__)


@dataclass
class PrefillGraph:
    graph: torch.cuda.CUDAGraph
    batch: Batch
    linear_copy: MixedLinearCopyPlan | None


class PrefillGraphRunner:
    def __init__(self, engine, logits_buf: torch.Tensor | None):
        self.graphs: dict[tuple[int, ...], PrefillGraph] = {}
        self.pool = engine.decode_graph_runner.pool
        self.logits_buf = logits_buf
        self.backend = engine.attn_backend
        self.linear_backend = engine.linear_attn_backend if engine.config.model_config.is_hybrid else None
        self.max_tokens = self.token_limit(engine.config)
        self.buckets = self.buckets_for(engine)
        if not self.buckets:
            return
        assert self.pool is not None and self.logits_buf is not None
        # The largest request count sizes the shared FlashInfer index workspace.
        for partition in sorted(self.buckets, key=lambda p: (len(p), sum(p)), reverse=True):
            batch = self._capture_batch(engine, partition)
            self.backend.make_prefill_capture(batch, engine.max_seq_len)
            graph = torch.cuda.CUDAGraph()
            output = self.logits_buf[:batch.size]
            with engine.ctx.forward_batch(batch):
                engine.model.forward()
                with torch.cuda.graph(graph, pool=self.pool, stream=engine.stream):
                    output.copy_(engine.model.forward())
            linear_copy = (MixedLinearCopyPlan(batch.linear_attn_metadata)
                           if self.linear_backend is not None else None)
            if linear_copy is not None:
                linear_copy.copy(batch.linear_attn_metadata)
            self._copy_inputs(batch, batch)
            self.graphs[partition] = PrefillGraph(graph, batch, linear_copy)
        logger.info_rank0(f"Captured {len(self.graphs)} prefill CUDA graphs (max={self.max_tokens} tokens)")

    @staticmethod
    def token_limit(config) -> int:
        cap = (PREFILL_HYBRID_PARTITION_MAX_TOKENS if config.prefill_graph_mode == "hybrid"
               else PREFILL_GRAPH_MAX_TOKENS)
        return min(config.max_prefill_tokens, cap)

    @staticmethod
    def enabled_for(engine) -> bool:
        return (engine.config.prefill_graph_mode in ("hybrid", "partition")
                and engine.decode_graph_runner.max_graph_bs > 0
                and not engine.config.enable_specualtive_decoding
                and hasattr(engine.attn_backend, "make_prefill_capture"))

    @classmethod
    def buckets_for(cls, engine) -> tuple[tuple[int, ...], ...]:
        if not cls.enabled_for(engine):
            return ()
        config = engine.config
        return tuple(
            p for p in full_prefill_buckets(cls.token_limit(config), config.cache_config.prefill_alignment)
            if len(p) <= config.max_running_req
        )

    def _partition(self, batch: Batch) -> tuple[int, ...] | None:
        if not self.graphs or not batch.is_prefill or batch.hidden_captor is not None or not batch.reqs:
            return None
        if batch.prefill_partition and batch.prepared_indices is not None:
            return batch.prefill_partition if batch.prefill_partition in self.graphs else None
        lengths = [req.extend_len for req in batch.reqs]
        if sum(lengths) > self.max_tokens:
            return None
        return select_prefill_partition(self.buckets, lengths)

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        return self._partition(batch) is not None

    def order_batch(self, batch: Batch) -> bool:
        partition = self._partition(batch)
        if partition is None:
            return False
        batch.reqs = sorted(batch.reqs, key=lambda req: req.extend_len, reverse=True)
        batch.prefill_partition = partition
        batch.prefill_token_capacity = sum(partition)
        return True

    def prepare_indices(self, engine, batch: Batch):
        cache = engine.ctx.kv_cache
        page_size = getattr(cache, "attention_page_size", getattr(cache, "kv_page_size", 1))
        packet = BatchIndices.make_prefill_graph(batch, engine.device, page_size)
        batch.prepared_indices = packet
        batch.positions, mapping, batch.out_loc = make_batch_mapping(
            packet, engine.page_table, decode=True, dummy_row=engine.dummy_req.table_idx,
        )
        packet.token_table_ids = mapping[0][:packet.num_tokens]
        batch.sample_indices, batch.sample_req_indices = packet.sample_tuple
        return mapping, packet.write_tuple

    def prepare_linear_metadata(self, batch: Batch) -> None:
        if self.linear_backend is None:
            return
        # Prepare from only the real token mappings. The graph consumes the normalized metadata.
        actual = Batch(batch.reqs, "prefill")
        actual.padded_reqs = actual.reqs
        actual.cache_metadata = batch.cache_metadata
        packet = actual.prepared_indices = batch.prepared_indices
        actual.positions = batch.positions[:packet.num_tokens]
        actual.out_loc = batch.out_loc[:packet.num_tokens]
        self.linear_backend.prepare_metadata(actual)
        batch.linear_attn_metadata = prepare_prefill_linear_metadata(
            actual, batch.prefill_token_capacity, len(batch.prefill_partition),
        )

    def _capture_batch(self, engine, partition):
        # Serve small max-sequence configurations without indexing past their dummy row.
        lengths = (min(capacity, engine.max_seq_len) for capacity in partition)
        batch = Batch([
            replace(engine.dummy_req, input_ids=torch.zeros(length, dtype=torch.int32),
                    max_device_len=length + 1)
            for length in lengths
        ], "prefill")
        batch.padded_reqs = batch.reqs
        batch.prefill_partition = partition
        batch.prefill_token_capacity = sum(partition)
        if engine.config.cache_type == "logstate":
            batch.cache_metadata = LogStateCacheMetadata(first_offsets=[0] * batch.size)
        self.prepare_indices(engine, batch)
        self.prepare_linear_metadata(batch)
        self.backend.prepare_prefill_graph_metadata(batch)
        batch.input_ids = torch.zeros(batch.prefill_token_capacity, dtype=torch.int32, device=engine.device)
        return batch

    @staticmethod
    def _copy_inputs(batch: Batch, target: Batch) -> None:
        count = len(batch.sample_indices)
        copy_metadata(
            (batch.input_ids, batch.positions, batch.out_loc, batch.sample_indices),
            (target.input_ids, target.positions, target.out_loc, target.sample_indices[:count]),
        )

    def replay(self, batch: Batch, *, profiler=None) -> torch.Tensor:
        captured = self.graphs[batch.prefill_partition]
        stage = profiler.record_stage if profiler is not None else lambda _: nullcontext()
        with stage("graph_copy_inputs"):
            self._copy_inputs(batch, captured.batch)
        with stage("graph_attention_metadata"):
            self.backend.prepare_prefill_replay(captured.batch, batch)
        with stage("graph_linear_metadata"):
            if captured.linear_copy is not None:
                captured.linear_copy.copy(batch.linear_attn_metadata)
        with stage("graph_replay"):
            captured.graph.replay()
        return self.logits_buf[:len(batch.sample_indices)]

    def destroy_cuda_graphs(self):
        self.graphs.clear()
