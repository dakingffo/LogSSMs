from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from logssms.cache.factory import get_cache_factory
from logssms.cache.logstate.frame_pool import MHALogStatePool
from logssms.cache.marconi.manager import marconi_cost
from logssms.distributed import DistributedInfo
from logssms.distributed.info import tp_override
from logssms.engine.config import EngineConfig
from logssms.kernel.linear_attention.logstate import (
    copy_states,
    restore_log_state_chains,
)
from logssms.models.config import ModelConfig, RotaryConfig
from logssms.server.args import parse_args
from tests.logstate_helpers import decay_view, head_view, write_head


QWEN_MODEL_PATH = "/home/daking/models/huggingface/Qwen3.5-0.8B"
FALCON_MODEL_PATH = "/home/daking/models/huggingface/Falcon-H1-0.5B-Instruct"


def _make_dummy_model_config(*, default_state_dtype: str | None = None) -> ModelConfig:
    return ModelConfig(
        num_layers=2,
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=64,
        hidden_size=256,
        vocab_size=1024,
        rms_norm_eps=1e-6,
        rotary_config=RotaryConfig(rotary_dim=64, max_position=4096, base=10000.0, scaling=None),
        tie_word_embeddings=False,
        architectures=["LlamaForCausalLM"],
        default_state_dtype=default_state_dtype,
    )


def test_state_cache_dtype_cli_and_auto_resolution():
    # Qwen3-Next / Qwen3.5 / Qwen3.6 defaults to float32 under --state-cache-dtype auto.
    qwen_auto = parse_args(["--model", QWEN_MODEL_PATH, "--dummy-weight", "--dtype", "bfloat16"])
    assert qwen_auto.state_cache_dtype is None
    qwen_engine_auto = EngineConfig(
        model_path=qwen_auto.model_path,
        tp_info=DistributedInfo(0, 1),
        dtype=qwen_auto.dtype,
        state_cache_dtype=qwen_auto.state_cache_dtype,
    )
    assert qwen_engine_auto.state_dtype == torch.float32

    qwen_bf16 = parse_args([
        "--model", QWEN_MODEL_PATH, "--dummy-weight", "--dtype", "bfloat16",
        "--state-cache-dtype", "bfloat16",
    ])
    assert qwen_bf16.state_cache_dtype == torch.bfloat16
    assert EngineConfig(
        model_path=qwen_bf16.model_path,
        tp_info=DistributedInfo(0, 1),
        dtype=qwen_bf16.dtype,
        state_cache_dtype=qwen_bf16.state_cache_dtype,
    ).state_dtype == torch.bfloat16

    # Falcon-H1 defaults to model dtype (bfloat16) under auto, overridable to float32.
    falcon_auto = parse_args(["--model", FALCON_MODEL_PATH, "--dummy-weight", "--dtype", "bfloat16"])
    assert falcon_auto.state_cache_dtype is None
    assert EngineConfig(
        model_path=falcon_auto.model_path,
        tp_info=DistributedInfo(0, 1),
        dtype=falcon_auto.dtype,
        state_cache_dtype=falcon_auto.state_cache_dtype,
    ).state_dtype == torch.bfloat16

    falcon_fp32 = parse_args([
        "--model", FALCON_MODEL_PATH, "--dummy-weight", "--dtype", "bfloat16",
        "--state-cache-dtype", "float32",
    ])
    assert falcon_fp32.state_cache_dtype == torch.float32
    assert EngineConfig(
        model_path=falcon_fp32.model_path,
        tp_info=DistributedInfo(0, 1),
        dtype=falcon_fp32.dtype,
        state_cache_dtype=falcon_fp32.state_cache_dtype,
    ).state_dtype == torch.float32

    # ModelConfig.resolved_state_dtype respects explicit default_state_dtype (e.g. mamba_ssm_dtype).
    assert _make_dummy_model_config(default_state_dtype=None).resolved_state_dtype(torch.bfloat16) == torch.bfloat16
    assert _make_dummy_model_config(default_state_dtype="float32").resolved_state_dtype(torch.bfloat16) == torch.float32
    assert _make_dummy_model_config(default_state_dtype="float16").resolved_state_dtype(torch.bfloat16) == torch.float16


@pytest.mark.parametrize("cache_type", ["naive", "radix", "marconi", "logstate"])
def test_all_cache_managers_plan_and_allocate_state_dtype(cache_type: str):
    device = torch.device("cpu")
    factory = get_cache_factory(cache_type)
    budget = 512 << 20

    cfg_bf16 = EngineConfig(
        model_path=FALCON_MODEL_PATH,
        tp_info=DistributedInfo(0, 1),
        dtype=torch.bfloat16,
        state_cache_dtype=torch.bfloat16,
        max_running_req=2,
        max_seq_len_override=2048,
        cache_type=cache_type,
    )
    cfg_fp32 = EngineConfig(
        model_path=FALCON_MODEL_PATH,
        tp_info=DistributedInfo(0, 1),
        dtype=torch.bfloat16,
        state_cache_dtype=torch.float32,
        max_running_req=2,
        max_seq_len_override=2048,
        cache_type=cache_type,
    )
    assert cfg_bf16.state_dtype == torch.bfloat16
    assert cfg_fp32.state_dtype == torch.float32

    with tp_override(DistributedInfo(0, 1)):
        plan_bf16 = factory.plan(cfg_bf16, budget, None)
        plan_fp32 = factory.plan(cfg_fp32, budget, None)
        res_fp32 = factory.allocate(cfg_fp32, plan_fp32, device, cfg_fp32.dtype)

        assert res_fp32.kv_pool.k_cache(0).dtype == torch.bfloat16
        assert res_fp32.kv_pool.v_cache(0).dtype == torch.bfloat16

        if cache_type in ("naive", "radix"):
            spec = cfg_fp32.model_config.make_linear_cache_spec(1)
            state_elems = spec.num_layers * (
                spec.state_shape[0] * spec.state_shape[1] * spec.state_shape[2]
            )
            assert plan_fp32.cache_per_state - plan_bf16.cache_per_state == state_elems * 2
            assert res_fp32.linear_state.recurrent_state.dtype == torch.float32
            assert res_fp32.linear_state.conv_state.dtype == torch.bfloat16
            assert res_fp32.linear_state.state_dtype == torch.float32
        elif cache_type == "marconi":
            pool = res_fp32.kv_pool
            assert pool.dtype == torch.bfloat16
            assert pool.state_dtype == torch.float32
            assert pool.recurrent_state.dtype == torch.float32
            assert pool.conv_state.dtype == torch.bfloat16
            assert plan_fp32.layout.state_blocks_per_group >= plan_bf16.layout.state_blocks_per_group
            assert marconi_cost(cfg_fp32, plan_fp32.layout).state_bytes > marconi_cost(
                cfg_bf16, plan_bf16.layout
            ).state_bytes
            # Verify mixed bf16/fp32 state writes do not corrupt sibling KV blocks.
            a = pool.allocate_state()
            b = pool.allocate_state()
            kv_blocks = pool.allocator.allocate(2)
            pool.storage[:, list(kv_blocks)] = 7
            for begin in pool.state_blocks[a][:: plan_fp32.layout.state_blocks_per_group]:
                pool.recurrent_state[begin].fill_(1.25)
                pool.conv_state[begin].fill_(2.5)
            pool.copy_state(a, b)
            for src, dst in zip(
                pool.state_blocks[a][:: plan_fp32.layout.state_blocks_per_group],
                pool.state_blocks[b][:: plan_fp32.layout.state_blocks_per_group],
            ):
                torch.testing.assert_close(pool.recurrent_state[src], pool.recurrent_state[dst])
                torch.testing.assert_close(pool.conv_state[src], pool.conv_state[dst])
            pool.zero_state(b)
            assert pool.storage[:, list(kv_blocks)].eq(7).all()
            pool.release_state(a)
            pool.release_state(b)
            pool.allocator.release(kv_blocks)
        else:
            pool = res_fp32.kv_pool
            assert isinstance(pool, MHALogStatePool)
            assert pool.dtype == torch.bfloat16
            assert pool.state_dtype == torch.float32
            assert pool.layout.head_recurrent_state_bytes == (
                pool.layout.head_k_dim * pool.layout.head_v_dim * 4
            )
            assert pool.layout.log_payload_bytes == (
                pool.layout.num_linear_layers
                * pool.page_size
                * (
                    pool.layout.num_key_heads * pool.layout.head_k_dim
                    + pool.layout.num_value_heads * pool.layout.head_v_dim
                )
                * 2
            )
            alloc = pool.reserve(logs=1, works=1)
            assert alloc is not None
            _, [log_slot], [work_slot] = alloc
            assert pool.read_states(torch.tensor([work_slot]), 0).dtype == torch.float32
            assert pool.read_conv(torch.tensor([log_slot]), torch.tensor([0]), 0).dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dims", [(128, 128), (64, 64)])
def test_logstate_cuda_construction_bf16_log_fp32_state(dims):
    torch.manual_seed(17)
    K, V = dims
    H, HV, layers = 2, 4, 2
    device = torch.device("cuda")
    pool = MHALogStatePool(
        num_frames=256,
        page_size=64,
        granularity=16,
        num_attention_layers=2,
        num_kv_heads=2,
        head_dim=128,
        num_linear_layers=layers,
        num_key_heads=H,
        num_value_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        conv_dim=256,
        state_len=3,
        device=device,
        dtype=torch.bfloat16,
        state_dtype=torch.float32,
    )
    # Fragment free frames before allocating log and work slots.
    frag = pool.reserve(kv=64)
    assert frag is not None
    pool.release_kv(frag[0][::2])

    allocated = pool.reserve(logs=1, works=4)
    assert allocated is not None
    log = allocated[1][0]
    base, out_from_zero, out_from_base, copied = allocated[2]

    # Guard frame canary: ensure untouched kv frame stays exact.
    sentinel_kv = pool.reserve(kv=1)
    assert sentinel_kv is not None
    guard_frame = sentinel_kv[0][0]
    pool.storage[guard_frame].fill_(0x5A)

    expected = []
    for layer in range(layers):
        # Use values requiring FP32 precision beyond BF16 (7-bit mantissa) in base state.
        initial = torch.randn(HV, K, V, device=device, dtype=torch.float32) * 0.01 + 1.00390625e-2
        pool.write_states(torch.tensor([base], device=device), layer, initial[None])
        # Verify stored base is exact FP32, not truncated to BF16!
        torch.testing.assert_close(
            pool.read_states(torch.tensor([base], device=device), layer)[0],
            initial,
            atol=0.0,
            rtol=0.0,
        )
        keys = torch.nn.functional.normalize(torch.randn(64, H, K, device=device), dim=-1).to(
            torch.bfloat16
        )
        values = torch.randn(64, HV, V, device=device, dtype=torch.bfloat16) * 0.02
        gates = -torch.rand(64, HV, device=device) * 0.03
        for head in range(HV):
            write_head(pool, log, layer, head, keys[:, head // (HV // H)].flatten(), state=False, index=slice(None, 64 * K))
            write_head(pool, log, layer, head, values[:, head].flatten(), state=False, index=slice(64 * K, None))
        decay_view(pool, log)[layer].copy_(gates)

        expanded = keys.float().repeat_interleave(HV // H, 1)
        s0 = torch.zeros(HV, K, V, device=device, dtype=torch.float32)
        for t in range(40):
            s0 = s0 * gates[t].exp()[:, None, None] + expanded[t, :, :, None] * values[t].float()[:, None, :]
        s1 = initial.clone()
        for t in range(8, 52):
            s1 = s1 * gates[t].exp()[:, None, None] + expanded[t, :, :, None] * values[t].float()[:, None, :]
        expected.append((s0, s1))

    restore_log_state_chains(
        pool,
        [
            (None, [(log, 0, 16), (log, 16, 40)], out_from_zero),
            (base, [(log, 8, 52)], out_from_base),
        ],
    )
    copy_states(pool, [out_from_base], [copied])

    for layer, (exp_zero, exp_base) in enumerate(expected):
        got_zero = pool.read_states(torch.tensor([out_from_zero], device=device), layer)[0]
        got_base = pool.read_states(torch.tensor([out_from_base], device=device), layer)[0]
        got_copy = pool.read_states(torch.tensor([copied], device=device), layer)[0]
        assert got_zero.dtype == torch.float32
        assert got_base.dtype == torch.float32
        torch.testing.assert_close(got_zero, exp_zero, atol=2e-4, rtol=2e-3)
        torch.testing.assert_close(got_base, exp_base, atol=2e-4, rtol=2e-3)
        torch.testing.assert_close(got_copy, got_base, atol=0.0, rtol=0.0)

    assert pool.storage[guard_frame].eq(0x5A).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("dims", [(128, 128), (64, 64)])
@pytest.mark.parametrize("segmented", [False, True])
def test_gdn_logstate_prefill_and_decode_bf16_log_fp32_state(eager, dims, segmented):
    from logssms.kernel.linear_attention.vendor.fla import (
        ChunkLogIO,
        ChunkStateIO,
        chunk_gated_delta_rule_to_cache,
        fused_recurrent_gated_delta_rule_to_logstate,
    )
    from logssms.layers.linear_attention_backend.standard import PackedLinearIndices

    torch.manual_seed(23)
    K, V = dims
    H, HV, layers = 2, 4, 2
    device = torch.device("cuda")
    pool = MHALogStatePool(
        num_frames=1024 if segmented else 256,
        frame_bytes=4096 if segmented else None,
        page_size=64,
        granularity=16,
        num_attention_layers=2,
        num_kv_heads=2,
        head_dim=128,
        num_linear_layers=layers,
        num_key_heads=H,
        num_value_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        conv_dim=512,
        state_len=3,
        device=device,
        dtype=torch.bfloat16,
        state_dtype=torch.float32,
    )
    alloc = pool.reserve(logs=2, works=4)
    assert alloc is not None
    log_slots, work_slots = alloc[1], alloc[2]
    layer = 1

    # 1. Prefill (chunk_size=16) with FP32 state + BF16 log writes
    lengths = [20, 12]
    indices = PackedLinearIndices.from_lengths(lengths, device, 16)
    total = sum(lengths)
    q = torch.nn.functional.normalize(torch.randn(1, total, H, K, device=device), dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(1, total, H, K, device=device), dim=-1).to(torch.bfloat16)
    v = torch.randn(1, total, HV, V, device=device, dtype=torch.bfloat16) * 0.1
    gate = -torch.rand(1, total, HV, device=device, dtype=torch.float32) * 0.1
    beta = torch.rand(1, total, HV, device=device, dtype=torch.float32) * 0.5 + 0.1

    reads = torch.tensor(work_slots[:2], device=device, dtype=torch.int32)
    chunk_writes = torch.full((len(indices.chunk_indices),), -1, device=device, dtype=torch.int32)
    pool.write_states(reads, layer, torch.randn(2, HV, K, V, device=device, dtype=torch.float32) * 0.02)

    ref_pool = torch.zeros(4, 1, HV, K, V, device=device, dtype=torch.float32)
    ref_pool[:2, 0] = pool.read_states(reads, layer)
    ref_out, _ = chunk_gated_delta_rule_to_cache(
        q, k, v, gate, beta,
        ChunkStateIO(ref_pool, torch.arange(2, device=device, dtype=torch.int32), chunk_writes, torch.arange(2, device=device, dtype=torch.int32)),
        indices.cu_seqlens,
        chunk_size=16,
        **indices.fla_kwargs(),
    )

    log_token_slots = torch.tensor([log_slots[0]] * 16 + [log_slots[1]] * 4 + [log_slots[1]] * 12, device=device, dtype=torch.int32)
    token_offsets = torch.cat([torch.arange(20, device=device), torch.arange(12, device=device)]).int()
    log_io = ChunkLogIO(log_token_slots, token_offsets, pool.decay_frame_table, gate, 64, pool.layout.log_decay_bytes, H)
    state_io = ChunkStateIO(
        pool.storage.view(pool.state_dtype),
        reads,
        chunk_writes,
        reads,
        pool.payload_frame_table,
        pool.frame_bytes,
        pool.head_payload_bytes,
        layer=layer,
        num_layers=layers,
        granularity=16,
        page_size=64,
    )
    actual_out, _ = chunk_gated_delta_rule_to_cache(
        q, k, v, gate, beta, state_io, indices.cu_seqlens, chunk_size=16, **indices.fla_kwargs(), log_io=log_io,
    )
    torch.testing.assert_close(actual_out.float(), ref_out.float(), atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(pool.read_states(reads, layer), ref_pool[:2, 0], atol=1e-4, rtol=1e-3)
    # Logged keys remain bfloat16 despite state_dtype=float32.
    assert head_view(pool, log_slots[0], layer, 0, state=False).dtype == torch.bfloat16

    # 2. Decode replay / eager decode over a replay boundary (step 0..15)
    pool.zero_state(work_slots[2])
    pool.zero_state(work_slots[3])
    dq = torch.randn(2, 1, H, K, device=device, dtype=torch.bfloat16) * 0.2
    dk = torch.randn(2, 1, H, K, device=device, dtype=torch.bfloat16) * 0.2
    dv = torch.randn(2, 1, HV, V, device=device, dtype=torch.bfloat16) * 0.2
    dg = torch.randn(2, 1, HV, device=device, dtype=torch.bfloat16) * 0.5
    db = torch.randn(2, 1, HV, device=device, dtype=torch.bfloat16)
    A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(HV, device=device, dtype=torch.float32) * 0.1

    dec_works = torch.tensor(work_slots[2:], device=device, dtype=torch.int32)
    dec_logs = torch.tensor(log_slots, device=device, dtype=torch.int32)
    offsets = torch.zeros(2, device=device, dtype=torch.int32)
    counts = torch.zeros(2, device=device, dtype=torch.int32)

    from logssms.kernel.linear_attention.vendor.fla.fused_recurrent import fused_recurrent_gated_delta_rule_to_slots

    ref_dec_states = torch.zeros(2, 1, HV, K, V, device=device, dtype=torch.float32)
    dec_slot_ids = torch.arange(2, device=device, dtype=torch.int32)
    for step in range(16):
        dq.normal_(std=0.2)
        dk.normal_(std=0.2)
        dv.normal_(std=0.2)
        offsets.fill_(step)
        counts.fill_(step % 16)
        ref_dec_out = fused_recurrent_gated_delta_rule_to_slots(
            dq, dk, dv, dg, db, A_log, dt_bias, ref_dec_states, dec_slot_ids, dec_slot_ids, 0,
        )
        act_dec_out = fused_recurrent_gated_delta_rule_to_logstate(
            dq, dk, dv, dg, db, A_log, dt_bias, pool,
            dec_works, dec_logs, offsets, layer, counts, enable_eager_state=eager,
        )
        torch.testing.assert_close(act_dec_out.float(), ref_dec_out.float(), atol=2e-3, rtol=2e-2)
    # After step 15 (16th token), replay checkpoints materialize into FP32 work state; eager already wrote it.
    torch.testing.assert_close(pool.read_states(dec_works, layer), ref_dec_states[:, 0], atol=2e-3, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("segmented", [False, True])
def test_mamba2_logstate_bf16_log_fp32_state(eager, segmented):
    from logssms.kernel.linear_attention.vendor.fla.mamba2 import (
        mamba2_decode_to_logstate,
        mamba2_decode_to_slots,
        mamba2_prefill,
        prepare_mamba2,
    )
    from logssms.kernel.linear_attention.vendor.fla import ChunkLogIO, ChunkStateIO
    from logssms.layers.linear_attention_backend.standard import PackedLinearIndices
    from logssms.layers.mamba2 import Mamba2Config

    torch.manual_seed(41)
    config = Mamba2Config(4, 2, 64, 128, 3, 0)
    device = torch.device("cuda")
    pool = MHALogStatePool(
        num_frames=1024 if segmented else 256,
        frame_bytes=4096 if segmented else None,
        page_size=64,
        granularity=16,
        num_attention_layers=2,
        num_kv_heads=2,
        head_dim=128,
        num_linear_layers=1,
        num_key_heads=config.num_groups,
        num_value_heads=config.num_heads,
        head_k_dim=config.state_dim,
        head_v_dim=config.head_dim,
        conv_dim=config.conv_dim,
        state_len=3,
        device=device,
        dtype=torch.bfloat16,
        recurrent_type="mamba2",
        state_dtype=torch.float32,
    )
    alloc = pool.reserve(logs=2, works=4)
    assert alloc is not None
    log_slots, work_slots = alloc[1], alloc[2]

    # 1. Prefill matching FP32 slotted reference
    lengths = [18, 14]
    indices = PackedLinearIndices.from_lengths(lengths, device, 16)
    total = sum(lengths)
    xbc = torch.randn(total, config.conv_dim, device=device, dtype=torch.bfloat16) * 0.1
    dt = torch.randn(total, config.num_heads, device=device, dtype=torch.bfloat16) - 2
    A, bias, D = (torch.randn(config.num_heads, device=device) * 0.1 for _ in range(3))
    keys, queries, values, decay = prepare_mamba2(xbc, dt, A, bias, config)

    reads = torch.tensor(work_slots[:2], device=device, dtype=torch.int32)
    chunk_writes = torch.full((len(indices.chunk_indices),), -1, device=device, dtype=torch.int32)
    init = torch.randn(2, config.num_heads, config.state_dim, config.head_dim, device=device, dtype=torch.float32) * 0.02
    pool.write_states(reads, 0, init)

    ref_pool = torch.zeros(2, 1, config.num_heads, config.state_dim, config.head_dim, device=device, dtype=torch.float32)
    ref_pool[:, 0] = init
    ref_out = mamba2_prefill(
        xbc, keys, queries, values, decay, D,
        ChunkStateIO(ref_pool, torch.arange(2, device=device, dtype=torch.int32), chunk_writes, torch.arange(2, device=device, dtype=torch.int32)),
        indices, 16,
    )

    token_slots = torch.tensor([log_slots[0]] * 16 + [log_slots[1]] * 2 + [log_slots[1]] * 14, device=device, dtype=torch.int32)
    token_offsets = torch.cat([torch.arange(18, device=device), torch.arange(14, device=device)]).int()
    act_out = mamba2_prefill(
        xbc, keys, queries, values, decay, D,
        ChunkStateIO(
            pool.storage.view(pool.state_dtype),
            reads,
            chunk_writes,
            reads,
            pool.payload_frame_table,
            pool.frame_bytes,
            pool.head_payload_bytes,
            layer=0,
            num_layers=1,
            granularity=16,
            page_size=64,
        ),
        indices,
        16,
        log_io=ChunkLogIO(token_slots, token_offsets, pool.decay_frame_table, decay, 64, pool.layout.log_decay_bytes, config.num_groups),
    )
    torch.testing.assert_close(act_out.float(), ref_out.float(), atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(pool.read_states(reads, 0), ref_pool[:, 0], atol=1e-4, rtol=1e-3)

    # 2. Decode replay / eager decode over a replay boundary (step 0..15)
    pool.zero_state(work_slots[2])
    pool.zero_state(work_slots[3])
    dxbc = torch.randn(2, config.conv_dim, device=device, dtype=torch.bfloat16) * 0.1
    ddt = torch.randn(2, config.num_heads, device=device, dtype=torch.bfloat16) - 2
    dec_works = torch.tensor(work_slots[2:], device=device, dtype=torch.int32)
    dec_logs = torch.tensor(log_slots, device=device, dtype=torch.int32)
    pos = torch.zeros(2, device=device, dtype=torch.int32)
    counts = torch.zeros(2, device=device, dtype=torch.int32)
    meta = SimpleNamespace(work_slots=dec_works, log_slots=dec_logs, token_offsets=pos, replay_counts=counts)

    ref_dec_pool = SimpleNamespace(
        recurrent_state=torch.zeros(2, 1, config.num_heads, config.state_dim, config.head_dim, device=device, dtype=torch.float32)
    )
    ref_ids = torch.arange(2, device=device, dtype=torch.int32)
    ref_meta = SimpleNamespace(read_slots=ref_ids, write_slots=ref_ids)
    dec_cfg = SimpleNamespace(
        num_heads=config.num_heads,
        num_groups=config.num_groups,
        state_dim=config.state_dim,
        head_dim=config.head_dim,
        conv_dim=config.conv_dim,
        layer_idx=0,
        dt_scale=1.0,
    )
    for step in range(16):
        dxbc.normal_(std=0.1)
        pos.fill_(step)
        counts.fill_(step % 16)
        ref_dec = mamba2_decode_to_slots(
            dxbc, ddt, A, bias, D, dec_cfg, ref_dec_pool.recurrent_state,
            ref_meta.read_slots, ref_meta.write_slots,
        )
        act_dec = mamba2_decode_to_logstate(
            dxbc, ddt, A, bias, D, dec_cfg, pool, meta.work_slots, meta.log_slots,
            meta.token_offsets, meta.replay_counts, eager=eager,
        )
        torch.testing.assert_close(act_dec.float(), ref_dec.float(), atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(pool.read_states(dec_works, 0), ref_dec_pool.recurrent_state[:, 0], atol=2e-3, rtol=2e-2)
