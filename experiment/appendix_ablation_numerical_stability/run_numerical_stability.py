"""Appendix ablation: single-layer numerical stability of Direct Prefill vs. LogState
ParallelConstructionKernel across State dtypes (FP32 / BF16 / FP16) and lengths (64..8192)
using real Layer-0 weights from Qwen3.5-2B (GDN) and Falcon-H1-1.5B-Instruct (Mamba2).
"""
from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from logssms.cache.logstate.frame_pool import MHALogStatePool
from logssms.kernel import prepare_gdn
from logssms.kernel.linear_attention.logstate import restore_log_state_chains
from logssms.kernel.linear_attention.vendor.fla.mamba2 import mamba2_prefill, prepare_mamba2
from logssms.kernel.linear_attention.packed_conv import packed_causal_conv1d
from logssms.kernel.linear_attention.vendor.fla import (
    ChunkLogIO,
    ChunkStateIO,
    chunk_gated_delta_rule_to_cache,
)
from logssms.layers.linear_attention_backend.standard import PackedLinearIndices
from logssms.layers.mamba2 import Mamba2Config


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "results"

QWEN_PATH = Path(os.environ.get("QWEN_MODEL_PATH", Path.home() / "models/huggingface/Qwen3.5-2B"))
FALCON_PATH = Path(os.environ.get("FALCON_MODEL_PATH", Path.home() / "models/huggingface/Falcon-H1-1.5B-Instruct"))

LENGTHS = (64, 512, 2048, 8192)
CONT_LEN = 64
PAGE_SIZE = 64
GRANULARITY = 16
CHUNK_HOP = 512
STATE_DTYPES: tuple[tuple[str, torch.dtype], ...] = (
    ("FP32", torch.float32),
    ("BF16", torch.bfloat16),
    ("FP16", torch.float16),
)


def load_corpus_text(min_chars: int = 120_000) -> str:
    """Concatenate deterministic real Python source files from this repository."""
    parts: list[str] = []
    total = 0
    for path in sorted((REPO_ROOT / "python" / "logssms").rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        parts.append(f"# FILE: {path.relative_to(REPO_ROOT)}\n{text}\n")
        total += len(text)
        if total >= min_chars:
            break
    return "\n".join(parts)


def load_safetensors_subset(model_dir: Path, keys: set[str], device: torch.device) -> dict[str, torch.Tensor]:
    found: dict[str, torch.Tensor] = {}
    for file_path in sorted(glob.glob(str(model_dir / "*.safetensors"))):
        with safe_open(file_path, framework="pt", device=str(device)) as sf:
            for k in sf.keys():
                if k in keys:
                    found[k] = sf.get_tensor(k)
    missing = keys - found.keys()
    if missing:
        raise KeyError(f"Missing weights in {model_dir}: {sorted(missing)}")
    return found


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, *, zero_centered: bool) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = (1.0 + weight.float()) if zero_centered else weight.float()
    return (xf * inv_rms * w).to(x.dtype)


def rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float | None:
    if not torch.isfinite(actual).all():
        return None
    diff = (actual.double() - ref.double()).norm()
    denom = ref.double().norm().clamp_min(1e-12)
    return float((diff / denom).item())


def prepare_gdn_inputs(corpus: str, total_tokens: int, device: torch.device) -> dict[str, Any]:
    cfg = json.loads((QWEN_PATH / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    tok = AutoTokenizer.from_pretrained(str(QWEN_PATH))
    ids = tok.encode(corpus, add_special_tokens=False)
    while len(ids) < total_tokens:
        ids = ids + ids
    input_ids = torch.tensor(ids[:total_tokens], dtype=torch.long, device=device)

    prefix = "model.language_model."
    keys = {
        f"{prefix}embed_tokens.weight",
        f"{prefix}layers.0.input_layernorm.weight",
        f"{prefix}layers.0.linear_attn.in_proj_qkv.weight",
        f"{prefix}layers.0.linear_attn.in_proj_a.weight",
        f"{prefix}layers.0.linear_attn.in_proj_b.weight",
        f"{prefix}layers.0.linear_attn.conv1d.weight",
        f"{prefix}layers.0.linear_attn.A_log",
        f"{prefix}layers.0.linear_attn.dt_bias",
    }
    w = load_safetensors_subset(QWEN_PATH, keys, device)
    h = F.embedding(input_ids, w[f"{prefix}embed_tokens.weight"].to(torch.bfloat16))
    h = rms_norm(h, w[f"{prefix}layers.0.input_layernorm.weight"], tc["rms_norm_eps"], zero_centered=True)

    mixed_qkv = F.linear(h, w[f"{prefix}layers.0.linear_attn.in_proj_qkv.weight"].to(torch.bfloat16))
    gate_raw = F.linear(h, w[f"{prefix}layers.0.linear_attn.in_proj_a.weight"].to(torch.bfloat16))
    beta_raw = F.linear(h, w[f"{prefix}layers.0.linear_attn.in_proj_b.weight"].to(torch.bfloat16))

    conv_w = w[f"{prefix}layers.0.linear_attn.conv1d.weight"].to(torch.bfloat16)
    indices = PackedLinearIndices.from_lengths([total_tokens], device, GRANULARITY)
    conv_hist = torch.zeros((1, conv_w.shape[0], conv_w.shape[-1] - 1), device=device, dtype=torch.bfloat16)
    mixed_qkv = packed_causal_conv1d(mixed_qkv, conv_w, conv_hist, indices.cu_seqlens, indices.conv_chunks)

    nh_k = tc["linear_num_key_heads"]
    nh_v = tc["linear_num_value_heads"]
    dk = tc["linear_key_head_dim"]
    dv = tc["linear_value_head_dim"]
    q, k, v = torch.split(mixed_qkv, [nh_k * dk, nh_k * dk, nh_v * dv], dim=-1)
    q = q.reshape(1, total_tokens, nh_k, dk)
    k = k.reshape(1, total_tokens, nh_k, dk)
    v = v.reshape(1, total_tokens, nh_v, dv)

    q, k, v, g, beta = prepare_gdn(
        q, k, v,
        gate_raw.unsqueeze(0), beta_raw.unsqueeze(0),
        w[f"{prefix}layers.0.linear_attn.A_log"].float(),
        w[f"{prefix}layers.0.linear_attn.dt_bias"].to(torch.bfloat16),
    )
    return {
        "q": q, "k": k, "v": v, "g": g, "beta": beta,
        "nh_k": nh_k, "nh_v": nh_v, "dk": dk, "dv": dv,
        "conv_dim": conv_w.shape[0], "state_len": conv_w.shape[-1] - 1,
        "model_name": "Qwen3.5-2B",
    }


def gdn_fp64_reference(data: dict[str, Any], lengths: tuple[int, ...], cont_len: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    q = data["q"][0].double()
    k = data["k"][0].double()
    v = data["v"][0].double()
    g = data["g"][0].double()
    beta = data["beta"][0].double()
    nh_k, nh_v, dk, dv = data["nh_k"], data["nh_v"], data["dk"], data["dv"]
    ratio = nh_v // nh_k
    scale = dk ** -0.5

    total = max(lengths) + cont_len
    state = torch.zeros((nh_v, dk, dv), device=q.device, dtype=torch.float64)
    outputs = torch.empty((total, nh_v, dv), device=q.device, dtype=torch.float64)
    saved_states: dict[int, torch.Tensor] = {}
    target_set = set(lengths)

    for t in range(total):
        kt = k[t].repeat_interleave(ratio, dim=0)  # (nh_v, dk)
        qt = q[t].repeat_interleave(ratio, dim=0) * scale
        vt = v[t]  # (nh_v, dv)
        decay = torch.exp(g[t])[:, None, None]
        state = state * decay
        pred = torch.einsum("hkv,hk->hv", state, kt)
        delta = (vt - pred) * beta[t][:, None]
        state = state + kt[:, :, None] * delta[:, None, :]
        outputs[t] = torch.einsum("hkv,hk->hv", state, qt)
        if (t + 1) in target_set:
            saved_states[t + 1] = state.clone()

    return {L: (saved_states[L], outputs[L : L + cont_len].clone()) for L in lengths}


def prepare_mamba2_inputs(corpus: str, total_tokens: int, device: torch.device) -> dict[str, Any]:
    cfg = json.loads((FALCON_PATH / "config.json").read_text())
    tok = AutoTokenizer.from_pretrained(str(FALCON_PATH))
    ids = tok.encode(corpus, add_special_tokens=False)
    while len(ids) < total_tokens:
        ids = ids + ids
    input_ids = torch.tensor(ids[:total_tokens], dtype=torch.long, device=device)

    keys = {
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.mamba.in_proj.weight",
        "model.layers.0.mamba.conv1d.weight",
        "model.layers.0.mamba.conv1d.bias",
        "model.layers.0.mamba.A_log",
        "model.layers.0.mamba.dt_bias",
        "model.layers.0.mamba.D",
    }
    w = load_safetensors_subset(FALCON_PATH, keys, device)
    h = F.embedding(input_ids, w["model.embed_tokens.weight"].to(torch.bfloat16))
    h = (h.float() * float(cfg["embedding_multiplier"])).to(torch.bfloat16)
    h = rms_norm(h, w["model.layers.0.input_layernorm.weight"], cfg["rms_norm_eps"], zero_centered=False)
    h = (h.float() * float(cfg["ssm_in_multiplier"])).to(torch.bfloat16)

    mults = tuple(float(x) for x in cfg["ssm_multipliers"])
    mcfg = Mamba2Config(
        num_heads=cfg["mamba_n_heads"],
        num_groups=cfg["mamba_n_groups"],
        head_dim=cfg["mamba_d_head"],
        state_dim=cfg["mamba_d_state"],
        state_len=cfg["mamba_d_conv"] - 1,
        layer_idx=0,
        conv_scales=mults[1:4],
        dt_scale=mults[4],
    )
    projected = F.linear(h, w["model.layers.0.mamba.in_proj.weight"].to(torch.bfloat16))
    _z, xbc, dt = projected.split((mcfg.value_dim, mcfg.conv_dim, mcfg.num_heads), dim=-1)

    conv_w = w["model.layers.0.mamba.conv1d.weight"].to(torch.bfloat16)
    conv_b = w["model.layers.0.mamba.conv1d.bias"].to(torch.bfloat16)
    indices = PackedLinearIndices.from_lengths([total_tokens], device, GRANULARITY)
    conv_hist = torch.zeros((1, mcfg.conv_dim, mcfg.state_len), device=device, dtype=torch.bfloat16)
    xbc_conv = packed_causal_conv1d(
        xbc, conv_w, conv_hist, indices.cu_seqlens, indices.conv_chunks,
        bias=conv_b, input_boundaries=mcfg.conv_boundaries, input_scales=mcfg.conv_scales,
    )
    A_log = w["model.layers.0.mamba.A_log"].float()
    dt_bias = w["model.layers.0.mamba.dt_bias"].to(torch.bfloat16)
    D = w["model.layers.0.mamba.D"].float()
    keys_t, queries_t, values_t, decay_t = prepare_mamba2(xbc_conv, dt, A_log, dt_bias, mcfg)
    return {
        "xbc": xbc_conv, "keys": keys_t, "queries": queries_t, "values": values_t, "decay": decay_t,
        "D": D, "config": mcfg, "model_name": "Falcon-H1-1.5B",
    }


def mamba2_fp64_reference(data: dict[str, Any], lengths: tuple[int, ...], cont_len: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    cfg: Mamba2Config = data["config"]
    keys = data["keys"].double()
    queries = data["queries"].double()
    values = data["values"].double()
    decay = data["decay"].double()
    x_skip = data["xbc"][:, : cfg.value_dim].view(-1, cfg.num_heads, cfg.head_dim).double()
    D = data["D"].double()
    ratio = cfg.num_heads // cfg.num_groups

    total = max(lengths) + cont_len
    state = torch.zeros((cfg.num_heads, cfg.state_dim, cfg.head_dim), device=keys.device, dtype=torch.float64)
    outputs = torch.empty((total, cfg.num_heads, cfg.head_dim), device=keys.device, dtype=torch.float64)
    saved_states: dict[int, torch.Tensor] = {}
    target_set = set(lengths)

    for t in range(total):
        kt = keys[t].repeat_interleave(ratio, dim=0)
        qt = queries[t].repeat_interleave(ratio, dim=0)
        vt = values[t]
        state = state * torch.exp(decay[t])[:, None, None] + kt[:, :, None] * vt[:, None, :]
        outputs[t] = torch.einsum("hkv,hk->hv", state, qt) + D[:, None] * x_skip[t]
        if (t + 1) in target_set:
            saved_states[t + 1] = state.clone()

    return {L: (saved_states[L], outputs[L : L + cont_len].clone()) for L in lengths}


def make_pool(
    *,
    num_key_heads: int,
    num_value_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_dim: int,
    state_len: int,
    recurrent_type: str,
    state_dtype: torch.dtype,
    num_log_pages: int,
    device: torch.device,
) -> MHALogStatePool:
    # Choose frame size cleanly divisible by FP32 head payload (128*128*4=64KB or 256*64*4=64KB).
    # 2 * 1 * 64 * 2 * 256 * 2 = 131072 bytes = 128 KB per frame (2 FP32 heads per frame).
    frame_bytes = 2 * 1 * PAGE_SIZE * 2 * 256 * 2
    log_payload_bytes = PAGE_SIZE * (num_key_heads * head_k_dim + num_value_heads * head_v_dim) * 2
    state_bytes = num_value_heads * head_k_dim * head_v_dim * state_dtype.itemsize
    conv_snap_bytes = conv_dim * state_len * 2
    frames_per_log = math.ceil(log_payload_bytes / frame_bytes) + (PAGE_SIZE // GRANULARITY) * math.ceil(conv_snap_bytes / frame_bytes) + 1
    frames_per_work = math.ceil(state_bytes / frame_bytes) + math.ceil(conv_snap_bytes / frame_bytes)
    num_frames = num_log_pages * frames_per_log + 6 * frames_per_work + 32
    return MHALogStatePool(
        num_frames=num_frames,
        page_size=PAGE_SIZE,
        granularity=GRANULARITY,
        num_attention_layers=1,
        num_kv_heads=2,
        head_dim=256,
        num_linear_layers=1,
        num_key_heads=num_key_heads,
        num_value_heads=num_value_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        conv_dim=conv_dim,
        state_len=state_len,
        device=device,
        dtype=torch.bfloat16,
        recurrent_type=recurrent_type,
        state_dtype=state_dtype,
    )


def time_reconstruction(pool: MHALogStatePool, segments: list[tuple[int, int, int]], out_slot: int) -> float:
    for _ in range(5):
        restore_log_state_chains(pool, [(None, segments, out_slot)])
    torch.cuda.synchronize()
    times = []
    for _ in range(20):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        restore_log_state_chains(pool, [(None, segments, out_slot)])
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return float(times[len(times) // 2])


def run_gdn_case(
    data: dict[str, Any],
    ref_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
    dtype_name: str,
    state_dtype: torch.dtype,
    L: int,
    device: torch.device,
) -> dict[str, Any]:
    num_pages = L // PAGE_SIZE
    pool = make_pool(
        num_key_heads=data["nh_k"],
        num_value_heads=data["nh_v"],
        head_k_dim=data["dk"],
        head_v_dim=data["dv"],
        conv_dim=data["conv_dim"],
        state_len=data["state_len"],
        recurrent_type="gdn",
        state_dtype=state_dtype,
        num_log_pages=num_pages,
        device=device,
    )
    alloc = pool.reserve(logs=num_pages, works=4)
    assert alloc is not None
    log_slots, works = alloc[1], alloc[2]
    prefill_slot, chunked_slot, recon_slot, cont_tmp = works
    for s in works:
        pool.zero_state(s)

    # 1. Single-pass Direct Prefill on [0, L) writing BF16 Logs + final state_dtype state
    indices = PackedLinearIndices.from_lengths([L], device, GRANULARITY)
    read_t = torch.tensor([prefill_slot], device=device, dtype=torch.int32)
    chunk_w = torch.full((len(indices.chunk_indices),), -1, device=device, dtype=torch.int32)
    token_slots = torch.tensor(log_slots, device=device, dtype=torch.int32).repeat_interleave(PAGE_SIZE)
    token_offsets = torch.arange(PAGE_SIZE, device=device, dtype=torch.int32).repeat(num_pages)

    chunk_gated_delta_rule_to_cache(
        data["q"][:, :L], data["k"][:, :L], data["v"][:, :L], data["g"][:, :L], data["beta"][:, :L],
        ChunkStateIO(
            pool.storage.view(pool.state_dtype), read_t, chunk_w, read_t,
            pool.payload_frame_table, pool.frame_bytes, pool.head_payload_bytes,
            layer=0, num_layers=1, granularity=GRANULARITY, page_size=PAGE_SIZE,
        ),
        indices.cu_seqlens,
        chunk_size=GRANULARITY,
        **indices.fla_kwargs(),
        log_io=ChunkLogIO(
            token_slots, token_offsets, pool.decay_frame_table, data["g"][:, :L],
            PAGE_SIZE, pool.layout.log_decay_bytes, data["nh_k"],
        ),
    )
    prefill_state = pool.read_states(read_t, 0)[0].clone()

    # 2. Multi-turn Chunked-512 Prefill (state materialized to state_dtype & reloaded every 512 tokens)
    chunked_t = torch.tensor([chunked_slot], device=device, dtype=torch.int32)
    hop = min(CHUNK_HOP, L)
    for start in range(0, L, hop):
        end = min(start + hop, L)
        hop_idx = PackedLinearIndices.from_lengths([end - start], device, GRANULARITY)
        hop_cw = torch.full((len(hop_idx.chunk_indices),), -1, device=device, dtype=torch.int32)
        chunk_gated_delta_rule_to_cache(
            data["q"][:, start:end], data["k"][:, start:end], data["v"][:, start:end],
            data["g"][:, start:end], data["beta"][:, start:end],
            ChunkStateIO(
                pool.storage.view(pool.state_dtype), chunked_t, hop_cw, chunked_t,
                pool.payload_frame_table, pool.frame_bytes, pool.head_payload_bytes,
                layer=0, num_layers=1, granularity=GRANULARITY, page_size=PAGE_SIZE,
            ),
            hop_idx.cu_seqlens,
            chunk_size=GRANULARITY,
            **hop_idx.fla_kwargs(),
        )
    chunked_state = pool.read_states(chunked_t, 0)[0].clone()

    # 3. LogState ParallelConstructionKernel reconstruction over full chain 0 -> L
    segments = [(slot, 0, PAGE_SIZE) for slot in log_slots]
    recon_ms = time_reconstruction(pool, segments, recon_slot)
    recon_t = torch.tensor([recon_slot], device=device, dtype=torch.int32)
    recon_state = pool.read_states(recon_t, 0)[0].clone()

    # 4. Downstream 64-token continuation output from prefill_slot vs recon_slot
    cont_idx = PackedLinearIndices.from_lengths([CONT_LEN], device, GRANULARITY)
    cont_cw = torch.full((len(cont_idx.chunk_indices),), -1, device=device, dtype=torch.int32)
    cont_out_slot = torch.tensor([cont_tmp], device=device, dtype=torch.int32)

    def run_cont(init_slot_t: torch.Tensor) -> torch.Tensor:
        out, _ = chunk_gated_delta_rule_to_cache(
            data["q"][:, L : L + CONT_LEN], data["k"][:, L : L + CONT_LEN],
            data["v"][:, L : L + CONT_LEN], data["g"][:, L : L + CONT_LEN],
            data["beta"][:, L : L + CONT_LEN],
            ChunkStateIO(
                pool.storage.view(pool.state_dtype), init_slot_t, cont_cw, cont_out_slot,
                pool.payload_frame_table, pool.frame_bytes, pool.head_payload_bytes,
                layer=0, num_layers=1, granularity=GRANULARITY, page_size=PAGE_SIZE,
            ),
            cont_idx.cu_seqlens,
            chunk_size=GRANULARITY,
            **cont_idx.fla_kwargs(),
        )
        return out[0]

    cont_prefill = run_cont(read_t)
    cont_chunked = run_cont(chunked_t)
    cont_recon = run_cont(recon_t)

    ref_state, ref_cont = ref_map[L]
    return {
        "operator": "GDN",
        "model": data["model_name"],
        "state_dtype": dtype_name,
        "length": L,
        "max_abs_ref_state": float(ref_state.abs().max().item()),
        "prefill_state_rel_l2": rel_l2(prefill_state, ref_state),
        "chunked512_state_rel_l2": rel_l2(chunked_state, ref_state),
        "recon_state_rel_l2": rel_l2(recon_state, ref_state),
        "recon_vs_prefill_rel_l2": rel_l2(recon_state, prefill_state) if torch.isfinite(prefill_state).all() else None,
        "prefill_cont_out_rel_l2": rel_l2(cont_prefill, ref_cont),
        "chunked512_cont_out_rel_l2": rel_l2(cont_chunked, ref_cont),
        "recon_cont_out_rel_l2": rel_l2(cont_recon, ref_cont),
        "recon_time_ms": recon_ms,
    }


def run_mamba2_case(
    data: dict[str, Any],
    ref_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
    dtype_name: str,
    state_dtype: torch.dtype,
    L: int,
    device: torch.device,
) -> dict[str, Any]:
    cfg: Mamba2Config = data["config"]
    num_pages = L // PAGE_SIZE
    pool = make_pool(
        num_key_heads=cfg.num_groups,
        num_value_heads=cfg.num_heads,
        head_k_dim=cfg.state_dim,
        head_v_dim=cfg.head_dim,
        conv_dim=cfg.conv_dim,
        state_len=cfg.state_len,
        recurrent_type="mamba2",
        state_dtype=state_dtype,
        num_log_pages=num_pages,
        device=device,
    )
    alloc = pool.reserve(logs=num_pages, works=4)
    assert alloc is not None
    log_slots, works = alloc[1], alloc[2]
    prefill_slot, chunked_slot, recon_slot, cont_tmp = works
    for s in works:
        pool.zero_state(s)

    # 1. Single-pass Direct Prefill on [0, L) writing BF16 Logs + final state_dtype state
    indices = PackedLinearIndices.from_lengths([L], device, GRANULARITY)
    read_t = torch.tensor([prefill_slot], device=device, dtype=torch.int32)
    chunk_w = torch.full((len(indices.chunk_indices),), -1, device=device, dtype=torch.int32)
    token_slots = torch.tensor(log_slots, device=device, dtype=torch.int32).repeat_interleave(PAGE_SIZE)
    token_offsets = torch.arange(PAGE_SIZE, device=device, dtype=torch.int32).repeat(num_pages)

    mamba2_prefill(
        data["xbc"][:L], data["keys"][:L], data["queries"][:L], data["values"][:L],
        data["decay"][:L], data["D"],
        ChunkStateIO(
            pool.storage.view(pool.state_dtype), read_t, chunk_w, read_t,
            pool.payload_frame_table, pool.frame_bytes, pool.head_payload_bytes,
            layer=0, num_layers=1, granularity=GRANULARITY, page_size=PAGE_SIZE,
        ),
        indices, GRANULARITY,
        log_io=ChunkLogIO(
            token_slots, token_offsets, pool.decay_frame_table, data["decay"][:L],
            PAGE_SIZE, pool.layout.log_decay_bytes, cfg.num_groups,
        ),
    )
    prefill_state = pool.read_states(read_t, 0)[0].clone()

    # 2. Multi-turn Chunked-512 Prefill
    chunked_t = torch.tensor([chunked_slot], device=device, dtype=torch.int32)
    hop = min(CHUNK_HOP, L)
    for start in range(0, L, hop):
        end = min(start + hop, L)
        hop_idx = PackedLinearIndices.from_lengths([end - start], device, GRANULARITY)
        hop_cw = torch.full((len(hop_idx.chunk_indices),), -1, device=device, dtype=torch.int32)
        mamba2_prefill(
            data["xbc"][start:end], data["keys"][start:end], data["queries"][start:end],
            data["values"][start:end], data["decay"][start:end], data["D"],
            ChunkStateIO(
                pool.storage.view(pool.state_dtype), chunked_t, hop_cw, chunked_t,
                pool.payload_frame_table, pool.frame_bytes, pool.head_payload_bytes,
                layer=0, num_layers=1, granularity=GRANULARITY, page_size=PAGE_SIZE,
            ),
            hop_idx, GRANULARITY,
        )
    chunked_state = pool.read_states(chunked_t, 0)[0].clone()

    # 3. LogState ParallelConstructionKernel reconstruction 0 -> L
    segments = [(slot, 0, PAGE_SIZE) for slot in log_slots]
    recon_ms = time_reconstruction(pool, segments, recon_slot)
    recon_t = torch.tensor([recon_slot], device=device, dtype=torch.int32)
    recon_state = pool.read_states(recon_t, 0)[0].clone()

    # 4. Downstream 64-token continuation output
    cont_idx = PackedLinearIndices.from_lengths([CONT_LEN], device, GRANULARITY)
    cont_cw = torch.full((len(cont_idx.chunk_indices),), -1, device=device, dtype=torch.int32)
    cont_out_slot = torch.tensor([cont_tmp], device=device, dtype=torch.int32)

    def run_cont(init_slot_t: torch.Tensor) -> torch.Tensor:
        return mamba2_prefill(
            data["xbc"][L : L + CONT_LEN], data["keys"][L : L + CONT_LEN],
            data["queries"][L : L + CONT_LEN], data["values"][L : L + CONT_LEN],
            data["decay"][L : L + CONT_LEN], data["D"],
            ChunkStateIO(
                pool.storage.view(pool.state_dtype), init_slot_t, cont_cw, cont_out_slot,
                pool.payload_frame_table, pool.frame_bytes, pool.head_payload_bytes,
                layer=0, num_layers=1, granularity=GRANULARITY, page_size=PAGE_SIZE,
            ),
            cont_idx, GRANULARITY,
        )

    cont_prefill = run_cont(read_t)
    cont_chunked = run_cont(chunked_t)
    cont_recon = run_cont(recon_t)

    ref_state, ref_cont = ref_map[L]
    return {
        "operator": "Mamba2",
        "model": data["model_name"],
        "state_dtype": dtype_name,
        "length": L,
        "max_abs_ref_state": float(ref_state.abs().max().item()),
        "prefill_state_rel_l2": rel_l2(prefill_state, ref_state),
        "chunked512_state_rel_l2": rel_l2(chunked_state, ref_state),
        "recon_state_rel_l2": rel_l2(recon_state, ref_state),
        "recon_vs_prefill_rel_l2": rel_l2(recon_state, prefill_state) if torch.isfinite(prefill_state).all() else None,
        "prefill_cont_out_rel_l2": rel_l2(cont_prefill, ref_cont),
        "chunked512_cont_out_rel_l2": rel_l2(cont_chunked, ref_cont),
        "recon_cont_out_rel_l2": rel_l2(cont_recon, ref_cont),
        "recon_time_ms": recon_ms,
    }


def _fmt_err(v: float | None) -> str:
    if v is None:
        return "NaN/Inf"
    return f"{v:.2e}"


def format_markdown(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Operator | State Dtype | Length $L$ | Prefill State Rel-$L_2$ | Chunked-512 State Rel-$L_2$ | "
        "Reconstruct State Rel-$L_2$ | Recon vs. Prefill Rel-$L_2$ | Prefill Cont. Out Rel-$L_2$ | "
        "Recon Cont. Out Rel-$L_2$ | Recon Time (ms) |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['operator']} ({r['model']}) | {r['state_dtype']} | {r['length']} | "
            f"{_fmt_err(r['prefill_state_rel_l2'])} | {_fmt_err(r['chunked512_state_rel_l2'])} | "
            f"{_fmt_err(r['recon_state_rel_l2'])} | {_fmt_err(r['recon_vs_prefill_rel_l2'])} | "
            f"{_fmt_err(r['prefill_cont_out_rel_l2'])} | {_fmt_err(r['recon_cont_out_rel_l2'])} | "
            f"{r['recon_time_ms']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total_tokens = max(LENGTHS) + CONT_LEN
    corpus = load_corpus_text()

    rows: list[dict[str, Any]] = []

    print("[1/2] Preparing GDN (Qwen3.5-2B Layer 0) + FP64 reference...")
    gdn_data = prepare_gdn_inputs(corpus, total_tokens, device)
    gdn_ref = gdn_fp64_reference(gdn_data, LENGTHS, CONT_LEN)
    for dtype_name, st_dtype in STATE_DTYPES:
        for L in LENGTHS:
            res = run_gdn_case(gdn_data, gdn_ref, dtype_name, st_dtype, L, device)
            rows.append(res)
            print(
                f"  GDN    {dtype_name:4s} L={L:4d}: "
                f"prefill={_fmt_err(res['prefill_state_rel_l2'])} "
                f"chunk512={_fmt_err(res['chunked512_state_rel_l2'])} "
                f"recon={_fmt_err(res['recon_state_rel_l2'])} "
                f"parity={_fmt_err(res['recon_vs_prefill_rel_l2'])} "
                f"cont_out={_fmt_err(res['recon_cont_out_rel_l2'])} "
                f"t={res['recon_time_ms']:.3f}ms"
            )
    del gdn_data, gdn_ref
    torch.cuda.empty_cache()

    print("[2/2] Preparing Mamba2 (Falcon-H1-1.5B Layer 0) + FP64 reference...")
    mamba_data = prepare_mamba2_inputs(corpus, total_tokens, device)
    mamba_ref = mamba2_fp64_reference(mamba_data, LENGTHS, CONT_LEN)
    for dtype_name, st_dtype in STATE_DTYPES:
        for L in LENGTHS:
            res = run_mamba2_case(mamba_data, mamba_ref, dtype_name, st_dtype, L, device)
            rows.append(res)
            print(
                f"  Mamba2 {dtype_name:4s} L={L:4d}: "
                f"prefill={_fmt_err(res['prefill_state_rel_l2'])} "
                f"chunk512={_fmt_err(res['chunked512_state_rel_l2'])} "
                f"recon={_fmt_err(res['recon_state_rel_l2'])} "
                f"parity={_fmt_err(res['recon_vs_prefill_rel_l2'])} "
                f"cont_out={_fmt_err(res['recon_cont_out_rel_l2'])} "
                f"t={res['recon_time_ms']:.3f}ms"
            )

    (OUT_DIR / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    md = format_markdown(rows)
    (OUT_DIR / "summary_table.md").write_text(md, encoding="utf-8")
    print("\nSaved results to:", OUT_DIR)


if __name__ == "__main__":
    main()
