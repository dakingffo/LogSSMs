"""CPU replay of FlashStates' vLLM block pool, frontier checkpoints and GDS."""

from collections import deque
from types import SimpleNamespace

import torch

from ..client import ReplayClient
from .source import REVISION, RequestStatus, hash_tokens, load_cache

BLOCK_SIZE = 576
COST_COEFFICIENTS = (2.230e-5, 4.34e-6)
LEAF_IDLE_SECONDS = 60
# Median inter-token interval in the C=16 FreeInference FlashStates run.
STEP_SECONDS = 0.012493107


class Request:
    skip_reading_prefix_cache = resumable = False
    cache_salt = lora_request = prompt_embeds = None
    mm_features = ()
    resume_from = 0
    num_in_flight_tokens = num_computed_tokens = num_preemptions = shared_prefix_boundary = 0
    status = RequestStatus.WAITING

    def __init__(self, index, record, hasher):
        self.index = index
        self.request_id = record["uid"]
        self.session_id = str(record["tree_id"])
        self.all_token_ids = record["prompt_token_ids"].tensor().tolist()
        self.num_prompt_tokens = self.num_tokens = len(self.all_token_ids)
        self.output = iter(record["generated_token_ids"])
        self.max_tokens = record["output_cap"]
        self.hasher = hasher
        self.block_hashes = []
        self.update_hashes()

    def update_hashes(self):
        self.block_hashes.extend(self.hasher(self))

    def sample(self):
        self.all_token_ids.append(next(self.output))
        self.num_tokens += 1
        if self.num_tokens % BLOCK_SIZE == 0:
            self.update_hashes()
        return self.num_tokens == self.num_prompt_tokens + self.max_tokens


def make_manager(api, case):
    model = case["model"]
    if model["name"] != "Qwen3.5-4B" or case["tp_size"] != 2:
        raise ValueError("Expected the FreeInference Qwen3.5-4B TP=2 cache layout")
    specs = api.kv_cache_interface
    attn = specs.FullAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    state = specs.MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((3, 4096), (16, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_cache_mode="align",
        page_size_padded=attn.page_size_bytes,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    assert state.page_size_bytes == attn.page_size_bytes
    layers = model["attention_layers"]
    page_bytes = layers * attn.page_size_bytes
    groups = [
        specs.KVCacheGroupSpec([f"{i}.{j}" for j in range(layers)], spec)
        for i, spec in enumerate([attn] + [state] * (model["linear_layers"] // layers))
    ]
    cfg = specs.KVCacheConfig(
        case["cache_bytes_per_rank"] // page_bytes, [], groups, prefix_cache_retention_interval=0
    )
    return api.kv_cache_manager.KVCacheManager(
        cfg, case["max_seq_len"], BLOCK_SIZE, BLOCK_SIZE, max_in_flight_tokens=2 * case["max_prefill_tokens"]
    ), page_bytes


class FlashReplay:
    def __init__(self, case, requests, concurrency, step_seconds=STEP_SECONDS):
        self.api = api = load_cache()
        self.client = ReplayClient(requests, case["max_running_requests"], None, concurrency, True, True)
        self.waiting = deque()
        self.running = []
        self.clock = 0.0
        self.step_seconds = step_seconds
        api.eviction.time = SimpleNamespace(monotonic=lambda: self.clock)
        self.cost = api.cost.PrefillCostModel(*COST_COEFFICIENTS)
        self.cache, self.block_bytes = make_manager(api, case)
        self.checkpoints = self.cache.checkpoints = api.manager.HybridCheckpointManager(
            self.cache.coordinator,
            hash_tokens,
            lambda: self.waiting,
            self.cost,
            eviction_leaf_last=True,
            eviction_leaf_idle_s=LEAF_IDLE_SECONDS,
        )
        self.limit = case["max_running_requests"]
        self.budget = case["max_prefill_tokens"]
        self.scheduler = SimpleNamespace(
            mamba_checkpoints=self.checkpoints,
            cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
            hash_block_size=BLOCK_SIZE,
            block_size=BLOCK_SIZE,
            mamba_partial_cache_hit=False,
            use_eagle_block_drop=False,
            num_hash_lookahead_tokens=0,
            mamba_has_prefill_checkpoint_blocks=True,
            mamba_prefill_checkpoint_alignment=64,
            max_num_scheduled_tokens=self.budget,
            scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
            mamba_shared_prefix_checkpoint=False,
            mamba_prefill_export=False,
        )
        self.hasher = api.kv_cache_utils.get_request_block_hasher(BLOCK_SIZE, hash_tokens)
        self.hits = {}
        self.steps = 0
        self.preemptions = 0
        self.replayed_tokens = 0

    def step(self):
        self.steps += 1
        for i in self.client.ready_requests():
            self.waiting.append(Request(i, self.client.records[i], self.hasher))
        self.cache.new_step_starts()
        budget = self.budget
        preempted = False
        scheduled = []
        boundaries = []
        for req in self.running:
            if not budget:
                break
            start = req.num_computed_tokens
            n = self.api.split(self.scheduler, req, min(budget, req.num_tokens - start))
            if not n:
                continue
            src = None
            if start > req.num_prompt_tokens and start % BLOCK_SIZE == 0:
                src = self.checkpoints.decode_boundary_sources(req)
            while self.cache.allocate_slots(req, n) is None:
                # FCFS preempts the last running request and defers admission one step.
                victim = self.running.pop()
                self.cache.free(victim)
                victim.status = RequestStatus.PREEMPTED
                victim.resume_from = max(victim.resume_from, victim.num_computed_tokens)
                victim.num_computed_tokens = 0
                victim.num_preemptions += 1
                self.preemptions += 1
                preempted = True
                self.waiting.appendleft(victim)
                if victim is req:
                    break
            if req.status == RequestStatus.PREEMPTED:
                break
            if src:
                boundaries.append((req, src))
            scheduled.append((req, start, n))
            budget -= n
        for req, src in boundaries:
            self.checkpoints.snapshot_decode_boundary(req, src)
        while not preempted and budget and self.waiting and len(self.running) < self.limit:
            req = self.waiting[0]
            blocks, hit, req.shared_prefix_boundary = self.cache.get_computed_blocks(req)
            self.checkpoints.admitted(req, hit, blocks, 0)
            n = self.api.split(self.scheduler, req, min(budget, req.num_tokens - hit), hit)
            if (
                not n
                or self.cache.allocate_slots(
                    req, n, hit, blocks, full_sequence_must_fit=True, has_scheduled_reqs=bool(self.running)
                )
                is None
            ):
                break
            self.checkpoints.allocated(req, hit)
            if req.status != RequestStatus.PREEMPTED:
                self.hits[req.request_id] = hit
            req.status = RequestStatus.RUNNING
            self.running.append(self.waiting.popleft())
            scheduled.append((req, hit, n))
            budget -= n
        if (
            not scheduled
            and not preempted
            and (self.waiting or self.running or not self.client.client_has_pending_completions)
        ):
            raise RuntimeError(f"Unable to admit a request at step {self.steps}")
        self.cache.take_new_block_ids()
        _, retained = self.cache.take_kv_cache_block_copies()
        if retained:
            self.cache.block_pool.free_blocks(retained)
        self.clock += self.step_seconds
        for req, start, n in scheduled:
            req.num_computed_tokens = start + n
            if start < req.resume_from:
                self.replayed_tokens += min(n, req.resume_from - start)
            if start < max(req.num_prompt_tokens, req.num_tokens - 1):
                self.clock += self.cost.seconds(start, start + n)
            if req.num_computed_tokens == req.num_tokens and req.sample():
                req.status = RequestStatus.FINISHED_LENGTH_CAPPED
                self.checkpoints.request_finished(req)
                self.cache.free(req)
                self.running.remove(req)
                self.client.complete(req.index)

    def run(self):
        size = len(self.client.records)
        while len(self.client.finished) < size:
            self.step()
            if self.steps % 25000 == 0:
                print(f"Step {self.steps}: {len(self.client.finished)}/{size} completed", flush=True)
        pool = self.cache.block_pool
        if pool.get_num_free_blocks() != pool.num_gpu_blocks - 1:
            raise RuntimeError("FlashStates replay leaked referenced blocks")
        return {
            "revision": REVISION,
            "block_size": BLOCK_SIZE,
            "block_bytes": self.block_bytes,
            "blocks": pool.num_gpu_blocks,
            "prefill_coefficients": COST_COEFFICIENTS,
            "leaf_idle_seconds": LEAF_IDLE_SECONDS,
            "step_seconds": self.step_seconds,
            "preemptions": self.preemptions,
            "preemption_replay_tokens": self.replayed_tokens,
            "steps": self.steps,
            "frontier_hits": self.checkpoints.frontiers.num_hits,
            "frontiers_published": self.checkpoints.frontiers.num_published,
            "evicted_units": self.checkpoints.eviction.num_evicted_units,
            "evicted_blocks": self.checkpoints.eviction.num_evicted_blocks,
        }
