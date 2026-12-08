from __future__ import annotations

from bisect import bisect_right
from collections import Counter, deque
from contextlib import ExitStack, contextmanager, nullcontext
from math import isfinite
from types import SimpleNamespace
from unittest.mock import patch

import torch

from logssms.cache import CacheResources
from logssms.cache.config import LogStateCacheConfig, MarconiCacheConfig
from logssms.cache.logstate.frame_pool import MHALogStatePool
from logssms.cache.logstate.layout import LogStateSlotLayout
from logssms.cache.logstate.manager import LogStateCacheManager
from logssms.cache.marconi.block_pool import HybridBlockPool
from logssms.cache.marconi.manager import (
    MarconiCacheManager,
    MarconiCachePlan,
    marconi_layout,
)
from logssms.cache.marconi.prefix_cache import MarconiPrefixCache
from logssms.core import ChunkedRequest, Request, SamplingParams
from logssms.distributed.info import DistributedInfo
from logssms.engine import Engine, ForwardOutput
from logssms.engine.mixed_graph import MixedGraphRunner
from logssms.models.config import RotaryConfig
from logssms.models.falcon_h1 import FalconH1Config
from logssms.models.qwen3_next import Qwen3_5Config
from logssms.utils import div_even
from logssms.scheduler.config import SchedulerConfig
from logssms.scheduler.scheduler import Scheduler

from datasets.parser import BlockPrompt


class CompletedEvent:
    def synchronize(self):
        pass

    def query(self):
        return True


class NumericalKernels:
    @staticmethod
    def copy_states(pool, sources, outputs):
        assert len(sources) == len(outputs)
        for slot in (*sources, *outputs):
            pool.allocator.slot(int(slot))

    @staticmethod
    def restore(pool, chains):
        for base, logs, output in chains:
            if base is not None:
                assert pool.allocator.slot(base).kind == "checkpoint"
            assert pool.allocator.slot(output).kind == "work"
            for slot, begin, end in logs:
                assert pool.allocator.slot(slot).kind == "log"
                assert 0 <= begin < end <= pool.page_size

    @staticmethod
    def copy_conv(pool, sources, source_granules, outputs, output_granules):
        for slot, granule in zip((*sources.tolist(), *outputs.tolist()),
                                 (*source_granules.tolist(), *output_granules.tolist())):
            pool.validate_conv(slot, granule)


class MetadataPool(MHALogStatePool):
    """Production allocation/descriptors with numerical storage on the meta device."""

    def __init__(self, **kwargs):
        super().__init__(device=torch.device("meta"), **kwargs)
        self._device = torch.device("cpu")
        self.kernels = NumericalKernels()
        for name in ("payload_frame_table", "conv_frame_table", "decay_frame_table"):
            setattr(self, name, torch.full_like(getattr(self, name), -1, device="cpu"))
        if self.segmented_kv:
            self.kv_frame_table = torch.full_like(self.kv_frame_table, -1, device="cpu")
        self.min_free_frames = self.allocator.free_frames

    def reserve(self, **kwargs):
        result = super().reserve(**kwargs)
        self.min_free_frames = min(self.min_free_frames, self.allocator.free_frames)
        return result

    def zero_state(self, slot):
        assert self.allocator.slot(slot).kind == "work"

    def zero_work_conv(self, slot):
        self.zero_state(slot)

    def zero_work_slots(self, slots):
        for slot in slots:
            self.zero_state(slot)

    def validate_conv(self, slot, granule):
        record = self.allocator.slot(int(slot))
        assert 0 <= granule < self.layout.num_granules
        assert record.conv

    def copy_conv_snapshot(self, source_slot, source_granule, output_slot, output_granule=0):
        self.validate_conv(source_slot, source_granule)
        self.validate_conv(output_slot, output_granule)


class MarconiMetadataPool(HybridBlockPool):
    """Production block/group allocation with tensor storage on the meta device."""

    def __init__(self, layout, num_blocks: int, dtype: torch.dtype, state_dtype: torch.dtype | None = None):
        super().__init__(layout, num_blocks, torch.device("meta"), dtype, state_dtype=state_dtype)
        self._device = torch.device("cpu")
        self.group_table = torch.zeros(num_blocks, layout.state_groups, device="cpu", dtype=torch.int64)

    def copy_state(self, source, target):
        assert source in self.state_blocks and target in self.state_blocks

    def zero_state(self, slot):
        assert slot in self.state_blocks


class _SyncFuture:
    def __init__(self, value):
        self._value = value

    def done(self):
        return True

    def result(self):
        return self._value


class _SyncExecutor:
    def submit(self, fn, *args, **kwargs):
        return _SyncFuture(fn(*args, **kwargs))

    def shutdown(self, wait=False, cancel_futures=False):
        pass


_KNOWN_MODEL_DIMS = {
    "Qwen3.5-0.8B": (8, 1024, 3584),
    "Qwen3.5-2B": (8, 2048, 6144),
    "Qwen3.5-4B": (16, 2560, 9216),
    "Falcon-H1-3B": (10, 2560, 6144),
}


def _resolve_state_dtype(case, model_config, dtype: torch.dtype = torch.bfloat16) -> torch.dtype:
    raw = case.get("state_cache_dtype")
    if raw is None:
        return dtype
    key = str(raw).lower()
    if key == "auto":
        return model_config.resolved_state_dtype(dtype)
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported state_cache_dtype in case: {raw!r}")
    return mapping[key]


def _build_model_config(case, max_seq_len):
    model = case["model"]
    name = model.get("name", "")
    recurrent_type = model.get("recurrent_type")
    if recurrent_type == "mamba2" or name.startswith("Falcon-H1"):
        attn_layers, lin_layers = model["attention_layers"], model["linear_layers"]
        if attn_layers != lin_layers:
            raise ValueError("Falcon-H1 requires parallel attention and Mamba-2 at every layer")
        defaults = _KNOWN_MODEL_DIMS.get(name, (10, 2560, 6144))
        return FalconH1Config(
            num_layers=attn_layers,
            num_qo_heads=model.get("attention_heads", defaults[0]),
            num_kv_heads=model["kv_heads"],
            head_dim=model["head_dim"],
            hidden_size=model.get("hidden_size", defaults[1]),
            vocab_size=model.get("vocab_size", 65537),
            rms_norm_eps=1e-5,
            rotary_config=RotaryConfig(model["head_dim"], max_seq_len, 100000000000.0, None),
            tie_word_embeddings=False,
            architectures=["FalconH1ForCausalLM"],
            intermediate_size=model.get("intermediate_size", defaults[2]),
            mamba_num_heads=model["linear_value_heads"],
            mamba_num_groups=model["linear_key_heads"],
            mamba_head_dim=model["linear_value_dim"],
            mamba_state_dim=model["linear_key_dim"],
            mamba_conv_kernel_size=model["conv_width"],
            mamba_conv_bias=True,
            mamba_proj_bias=False,
            projectors_bias=False,
            mamba_rms_norm=True,
            mamba_norm_before_gate=False,
            embedding_multiplier=1.0,
            lm_head_multiplier=0.015625,
            attention_in_multiplier=1.0,
            attention_out_multiplier=1.0,
            key_multiplier=1.0,
            ssm_in_multiplier=1.0,
            ssm_out_multiplier=1.0,
            ssm_multipliers=(1.0, 1.0, 1.0, 1.0, 1.0),
            mlp_multipliers=(1.0, 1.0),
        )
    attn_layers, lin_layers = model["attention_layers"], model["linear_layers"]
    total_layers = attn_layers + lin_layers
    interval = max(1, total_layers // max(1, attn_layers))
    layer_types = [
        "full_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(total_layers)
    ]
    defaults = _KNOWN_MODEL_DIMS.get(name, (16, 2560, 9216))
    num_qo_heads = model.get("attention_heads", defaults[0])
    hidden_size = model.get("hidden_size", defaults[1])
    intermediate_size = model.get("intermediate_size", defaults[2])
    return Qwen3_5Config(
        num_layers=total_layers,
        num_qo_heads=num_qo_heads,
        num_kv_heads=model["kv_heads"],
        head_dim=model["head_dim"],
        hidden_size=hidden_size,
        vocab_size=248320,
        rms_norm_eps=1e-6,
        rotary_config=RotaryConfig(64, max_seq_len, 10000000.0, None),
        tie_word_embeddings=True,
        architectures=["Qwen3_5ForConditionalGeneration"],
        default_state_dtype="float32",
        layer_types=layer_types,
        linear_num_key_heads=model["linear_key_heads"],
        linear_num_value_heads=model["linear_value_heads"],
        linear_key_head_dim=model["linear_key_dim"],
        linear_value_head_dim=model["linear_value_dim"],
        linear_conv_kernel_dim=model["conv_width"],
        intermediate_size=intermediate_size,
        hidden_act="silu",
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        shared_expert_intermediate_size=0,
        norm_topk_prob=False,
        mlp_only_layers=[],
        decoder_sparse_step=1,
        mtp_num_hidden_layers=0,
    )


_marconi_model_config = _build_model_config


def _make_marconi_manager(case, max_seq_len, *, block_size=128, bootstrap_multiplier=5):
    model_config = _build_model_config(case, max_seq_len)
    state_dtype = _resolve_state_dtype(case, model_config, torch.bfloat16)
    config = SimpleNamespace(
        model_config=model_config,
        tp_info=DistributedInfo(0, case["tp_size"]),
        dtype=torch.bfloat16,
        state_dtype=state_dtype,
        cache_config=MarconiCacheConfig(block_size=block_size, bootstrap_multiplier=bootstrap_multiplier),
        max_running_req=case["max_running_requests"],
        max_seq_len=max_seq_len,
    )
    layout = marconi_layout(config)
    block_bytes = layout.block_bytes(config.dtype.itemsize)
    num_blocks = case["cache_bytes_per_rank"] // block_bytes
    max_len = (max_seq_len + 63) // 64 * 64
    plan = MarconiCachePlan(
        num_blocks, num_blocks * layout.block_size, max_seq_len, max_len,
        layout, num_blocks, 0,
    )
    pool = MarconiMetadataPool(layout, num_blocks, config.dtype, state_dtype=state_dtype)
    dummy_page, = pool.allocator.allocate(1)
    dummy_state = pool.allocate_state()
    pool.zero_state(dummy_state)
    rows = case["max_running_requests"] + 1
    pages = torch.zeros((rows, max_len), dtype=torch.int32)
    pages[-1] = dummy_page * layout.block_size + torch.arange(max_len, dtype=torch.int32) % layout.block_size
    states = torch.full((rows, max_len), dummy_state, dtype=torch.int32)
    resources = CacheResources(pool, pages, pool, states, None)
    return MarconiCacheManager(resources, config, plan)


def logstate_replay_layout(case, max_seq_len):
    tp, g = case["tp_size"], case.get("granularity", LogStateCacheConfig.granularity)
    assert tp == case["gpu_count"] == 2
    model_config = _build_model_config(case, max_seq_len)
    spec = model_config.make_linear_cache_spec(tp)
    state_dtype = _resolve_state_dtype(case, model_config, torch.bfloat16)
    kv_heads_per_rank = div_even(model_config.num_kv_heads, tp, allow_replicate=True)
    kv_page_bytes = (2 * model_config.num_attention_layers * g * kv_heads_per_rank
                     * model_config.head_dim * torch.bfloat16.itemsize)
    num_v_heads, head_k_dim, head_v_dim = spec.state_shape
    conv_dim, state_len = spec.conv_shape
    layout = LogStateSlotLayout(
        page_size=g, granularity=g, num_linear_layers=spec.num_layers,
        num_key_heads=spec.num_groups, num_value_heads=num_v_heads,
        head_k_dim=head_k_dim, head_v_dim=head_v_dim, conv_dim=conv_dim, state_len=state_len,
        dtype=torch.bfloat16, state_dtype=state_dtype,
    )
    frame_bytes = layout.select_frame_bytes(kv_page_bytes, spec.recurrent_type)
    num_frames = layout.frame_capacity(case["cache_bytes_per_rank"], kv_page_bytes, frame_bytes)
    return model_config, spec.recurrent_type, kv_heads_per_rank, layout, frame_bytes, num_frames


def make_manager(case, mode, max_seq_len, window, half_life, *, enable_hit_materialization=False,
                 block_size=128, bootstrap_multiplier=5):
    if mode == "marconi":
        assert case["tp_size"] == case["gpu_count"]
        return _make_marconi_manager(
            case, max_seq_len,
            block_size=case.get("marconi_block_size", block_size),
            bootstrap_multiplier=case.get("marconi_bootstrap_multiplier", bootstrap_multiplier),
        )
    model_config, recurrent_type, kv_heads_per_rank, layout, frame_bytes, num_frames = logstate_replay_layout(
        case, max_seq_len,
    )
    g = layout.granularity
    pool = MetadataPool(
        num_frames=num_frames, frame_bytes=frame_bytes, page_size=g, granularity=g,
        num_attention_layers=model_config.num_attention_layers,
        num_kv_heads=kv_heads_per_rank, head_dim=model_config.head_dim,
        num_linear_layers=layout.num_linear_layers,
        num_key_heads=layout.num_key_heads, num_value_heads=layout.num_value_heads,
        head_k_dim=layout.head_k_dim, head_v_dim=layout.head_v_dim,
        conv_dim=layout.conv_dim, state_len=layout.state_len,
        dtype=layout.dtype, recurrent_type=recurrent_type, state_dtype=layout.state_dtype,
    )
    rows = case["max_running_requests"] + 1
    resources = CacheResources(
        kv_pool=pool, linear_state=pool,
        page_table=torch.zeros((rows, max_seq_len), dtype=torch.int32),
        state_table=torch.full((rows, max_seq_len), -1, dtype=torch.int32),
        work_state_table=torch.full((rows, 1), -1, dtype=torch.int32),
    )
    with patch.dict("os.environ", {"LOGSSMS_PROFILE_SCHEDULER": "1"}):
        manager = LogStateCacheManager(
            num_pages=pool.allocator.kv_page_capacity - 1, num_states=pool.allocator.descriptor_slots,
            num_work_states=rows, page_size=g, resources=resources, granularity=g,
            enable_merge_adjustment=mode == "online",
            enable_hit_materialization=enable_hit_materialization,
            min_sampling_len=window, hit_half_life=half_life,
        )
    # Only the CPU planner's instrumentation is enabled; no CUDA timing events.
    manager._profile_enabled = False
    manager._match_profile_enabled = False
    return manager


def cpu_batch_mapping(indices, page_table, *, decode=False, dummy_row=0):
    """CPU equivalent of the CUDA-only index expansion kernel."""
    size = indices.num_tokens + indices.prefill_padding
    positions = torch.zeros(size, dtype=torch.int32)
    rows = torch.full((size,), dummy_row, dtype=torch.int64)
    columns = torch.zeros(size, dtype=torch.int64)
    locations = torch.full((size,), -1, dtype=torch.int32)
    for i, row in enumerate(indices.table_ids.tolist()):
        begin, end = indices.cu_seqlens_q_cpu[i:i + 2].tolist()
        offset = indices.prefill_padding if i >= indices.padding_after else 0
        output = slice(begin + offset, end + offset)
        start = int(indices.cached_lens[i])
        pos = torch.arange(start, start + end - begin)
        positions[output], rows[output], columns[output] = pos, row, pos
        locations[output] = page_table[row, pos]
    if decode:
        pages = []
        for row, length in zip(indices.table_ids.tolist(), indices.seq_lens_cpu.tolist()):
            pages.append(page_table[row, :length:indices.page_size] // indices.page_size)
        indices.page_indices = torch.cat(pages)
    return positions, (rows, columns), locations


@contextmanager
def numerical_boundaries(mode="default"):
    def pin(tensor, *args, **kwargs):
        assert tensor.device.type == "cpu"
        return tensor

    with ExitStack() as stack:
        stack.enter_context(patch.dict("os.environ", {"LOGSSMS_PROFILE_SCHEDULER": "0"}))
        stack.enter_context(patch.object(torch.Tensor, "pin_memory", pin))
        stack.enter_context(patch("logssms.kernel.metadata.make_batch_mapping", cpu_batch_mapping))
        stack.enter_context(patch("logssms.kernel.linear_attention.logstate.copy_states",
                                  NumericalKernels.copy_states))
        stack.enter_context(patch(
            "logssms.layers.linear_attention_backend.mixed.prepare_mixed_linear_metadata",
            lambda *args: None,
        ))
        if mode == "marconi":
            orig_blocks = MarconiPrefixCache._blocks

            def cached_blocks(self, node):
                cached = getattr(node, "_cached_blocks", None)
                if cached is None:
                    cached = orig_blocks(self, node)
                    node._cached_blocks = cached
                return cached

            stack.enter_context(patch(
                "logssms.cache.marconi.manager.ProcessPoolExecutor",
                lambda *args, **kwargs: _SyncExecutor(),
            ))
            stack.enter_context(patch("torch.distributed.broadcast", lambda *args, **kwargs: None))
            stack.enter_context(patch.object(MarconiPrefixCache, "_blocks", cached_blocks))
        yield


class RecordedEngine(Engine):
    def __init__(self, scheduler, manager, records, max_seq_len):
        self.scheduler, self.records = scheduler, records
        self.config = scheduler.config
        self.device = torch.device("cpu")
        self.page_table = manager.page_table
        self.cache_resources = manager.resources
        self.cache_manager = manager
        self.ctx = SimpleNamespace(kv_cache=getattr(manager, "logstate_pool", getattr(manager, "pool", None)))
        self.stream = SimpleNamespace(wait_stream=lambda _: None)
        self.profiler = SimpleNamespace(enabled=False)
        self.prefill_graph_runner = None
        self.piecewise_graph_runner = None
        self.decode_graph_runner = SimpleNamespace(
            max_graph_bs=0, pool=None,
            can_use_cuda_graph=lambda _: False,
            pad_batch=lambda batch: setattr(batch, "padded_reqs", batch.reqs),
        )
        self.attn_backend = SimpleNamespace(
            uses_paged_indices=True, prepare_metadata=lambda _: None,
            prepare_mixed_metadata=lambda _: None,
        )
        self.linear_attn_backend = SimpleNamespace(prepare_metadata=lambda _: None)
        self.sampler = SimpleNamespace(prepare=lambda _: None, prepare_params=lambda _: None)
        self.max_seq_len = max_seq_len
        self.dummy_req = Request(
            torch.zeros(1, dtype=torch.int32), self.config.max_running_req, 0, 1, -1,
            SamplingParams(max_tokens=1), None, 2,
        )
        self.mixed_graph_runner = MixedGraphRunner(self, None)

    def prepare_batch(self, batch, cache_manager):
        self.scheduler.observe_admissions(batch)
        if batch.prefill_count:
            self.scheduler.prefill_steps.append(dict(
                phase=batch.phase,
                prefill_requests=batch.prefill_count,
                decode_requests=len(batch.decode_reqs),
                tokens=sum(req.extend_len for req in batch.prefill_reqs),
                requests=[dict(uid=req.uid, cached_len=req.cached_len,
                               device_len=req.device_len, tokens=req.extend_len)
                          for req in batch.prefill_reqs],
            ))
        return super().prepare_batch(batch, cache_manager)

    def forward_batch(self, batch, args):
        self.cache_manager.after_forward(batch)
        tokens = []
        for req in batch.reqs:
            if isinstance(req, ChunkedRequest):
                tokens.append(0)
                continue
            record = self.records[req.uid]
            index = req.device_len - len(record["prompt_token_ids"])
            assert index >= 0
            output = record["generated_token_ids"]
            # Overlap can submit one decode after a request's actual final token.
            tokens.append(output[min(index, len(output) - 1)])
        tensor = torch.tensor(tokens, dtype=torch.int32)
        return ForwardOutput(tensor, tensor, CompletedEvent())


class ReplayScheduler(Scheduler):
    """Run the production overlap loop with deterministic token playback and I/O."""

    def __init__(self, manager, records, case, batch_size, max_seq_len,
                 observe_admissions, *, tree_concurrency=None, dependencies=False, trace_overlap=False):
        self.records = records
        self.finished = set()
        self._outgoing_completions, self._incoming_completions = [], []
        self.active_trees = set()
        self.open_trees = set()
        self.peak_tree_concurrency = 0
        self.returned_tokens = {}
        self.dependencies = dependencies
        self.trace_overlap = trace_overlap
        self.arrival_batch_size = batch_size
        self.output_cap = case["output_cap"]
        self.observe_admissions = observe_admissions
        self.prefill_steps = []
        self.arrival_iterations = {}
        self.iteration = 0

        sessions = {}
        indices = {record["uid"]: i for i, record in enumerate(records)}
        self.children = [[] for _ in records]
        for uid, record in enumerate(records):
            sessions.setdefault(record["tree_id"], []).append(uid)
            if record["parent"] is not None:
                self.children[indices[record["parent"]]].append(uid)
        self.remaining = Counter(record["tree_id"] for record in records)
        self.unopened = deque(sessions.items())
        self.ready = []
        self.peak_session_inflight = 0
        if trace_overlap:
            self.session_inflight = Counter()
            self.trace_end_order = {}
            self.trace_completed_prefix = dict.fromkeys(sessions, 0)
            self.trace_required_prefix = [0] * len(records)
            for tree_id, uids in sessions.items():
                ends = []
                for uid in uids:
                    start = records[uid].get("t")
                    duration = records[uid].get("api_time")
                    if (start is None or duration is None or not isfinite(start)
                            or not isfinite(duration) or duration <= 0):
                        raise ValueError("Trace overlap requires finite arrival times and positive API durations")
                    ends.append((start + duration, uid))
                ends.sort()
                end_times, order = zip(*ends)
                self.trace_end_order[tree_id] = order
                for uid in uids:
                    self.trace_required_prefix[uid] = bisect_right(end_times, records[uid]["t"])
        self.tree_concurrency = tree_concurrency or (
            len(sessions) if dependencies else case["max_running_requests"]
        )

        cache_cfg = (manager.config.cache_config if isinstance(manager, MarconiCacheManager)
                     else LogStateCacheConfig(granularity=manager.granularity))
        config = SchedulerConfig(
            model_path=case["model"].get("name", "recorded-model"),
            dtype=torch.bfloat16, tp_info=DistributedInfo(0, case["tp_size"]),
            max_running_req=case["max_running_requests"],
            max_prefill_tokens=case.get("max_prefill_tokens", 8192),
            max_decode_tokens=case.get("max_decode_tokens"),
            scheduling_policy=case.get("scheduling_policy", "mixed"),
            mixed_prefill_tokens=case.get("mixed_prefill_tokens", 128),
            cache_type="marconi" if isinstance(manager, MarconiCacheManager) else "logstate",
            cache_config=cache_cfg, max_seq_len_override=max_seq_len, cuda_graph_max_bs=0,
        )
        # The replay case already supplies the model geometry, so no model files are needed.
        object.__setattr__(config, "model_config", _build_model_config(case, max_seq_len))
        self.config = config
        self.device = torch.device("cpu")
        self.engine = RecordedEngine(self, manager, records, max_seq_len)
        self.stream = object()
        self.engine_stream_ctx = nullcontext()
        self._init_scheduling(config, case["eos_token_id"])

    def _open_sessions(self):
        while self.unopened and len(self.open_trees) < self.tree_concurrency:
            tree_id, uids = self.unopened.popleft()
            self.open_trees.add(tree_id)
            self.ready.extend(uid for uid in uids if self.records[uid]["parent"] is None)
        self.peak_tree_concurrency = max(self.peak_tree_concurrency, len(self.open_trees))

    def _make_message(self, uid):
        from logssms.message import UserMsg

        record = self.records[uid]
        ids = record["prompt_token_ids"]
        self.arrival_iterations[uid] = self.iteration
        return UserMsg(
            uid, ids.tensor() if isinstance(ids, BlockPrompt) else torch.tensor(ids, dtype=torch.int32),
            SamplingParams(max_tokens=record.get("output_cap", self.output_cap),
                           ignore_eos=record.get("ignore_eos", False)),
            profile_tag=record["uid"], return_token_ids=True,
            cache_session_id=str(record["tree_id"]),
        )

    @property
    def client_has_pending_completions(self):
        return bool(self._outgoing_completions or self._incoming_completions)

    def receive_msg(self, *, blocking):
        # Model one receive interval for detokenization, streaming, and
        # client submission before the response can trigger a new request.
        visible, self._incoming_completions = (
            self._incoming_completions, self._outgoing_completions,
        )
        self._outgoing_completions = []
        release_changed = bool(visible) or (
            bool(self.unopened) and len(self.open_trees) < self.tree_concurrency
        )
        for uid in visible:
            tree_id = self.records[uid]["tree_id"]
            self.active_trees.discard(tree_id)
            if self.trace_overlap:
                self.session_inflight[tree_id] -= 1
                order = self.trace_end_order[tree_id]
                prefix = self.trace_completed_prefix[tree_id]
                while prefix < len(order) and order[prefix] in self.finished:
                    prefix += 1
                self.trace_completed_prefix[tree_id] = prefix
            self.remaining[tree_id] -= 1
            if self.remaining[tree_id] == 0:
                self.open_trees.remove(tree_id)
            self.ready.extend(self.children[uid])
        self._open_sessions()
        if self.trace_overlap:
            if not release_changed:
                return
            ready, self.ready = self.ready, []
            ready.sort(key=lambda uid: (self.records[uid]["t"], self.records[uid]["dispatch_index"]))
            for uid in ready:
                tree_id = self.records[uid]["tree_id"]
                if self.trace_required_prefix[uid] > self.trace_completed_prefix[tree_id]:
                    self.ready.append(uid)
                    continue
                self.session_inflight[tree_id] += 1
                self.peak_session_inflight = max(self.peak_session_inflight, self.session_inflight[tree_id])
                yield self._make_message(uid)
            return
        if self.dependencies:
            ready, self.ready = self.ready, []
            ready.sort(key=lambda uid: (self.records[uid].get("t", 0), self.records[uid]["dispatch_index"]))
            yield from map(self._make_message, ready)
            return

        blocked = []
        sent = 0
        for uid in sorted(self.ready, key=lambda uid: self.records[uid]["dispatch_index"]):
            tree_id = self.records[uid]["tree_id"]
            if tree_id in self.active_trees or sent == self.arrival_batch_size:
                blocked.append(uid)
                continue
            self.active_trees.add(tree_id)
            sent += 1
            yield self._make_message(uid)
        self.ready = blocked

    def send_result(self, replies):
        for reply in replies:
            record = self.records[reply.uid]
            output = self.returned_tokens.setdefault(reply.uid, [])
            assert reply.next_token == record["generated_token_ids"][len(output)]
            output.append(reply.next_token)
            if reply.finished:
                assert output == record["generated_token_ids"]
                self.finished.add(reply.uid)
                self._outgoing_completions.append(reply.uid)
