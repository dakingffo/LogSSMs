from functools import cache

import torch


@cache
def _cuda_arch(device_index: int) -> int:
    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability(device_index)
    return major * 10 + minor


def is_sm90_or_newer(device=None, *, arch: int | tuple[int, int] | None = None) -> bool:
    if arch is not None:
        return (arch if isinstance(arch, int) else arch[0] * 10 + arch[1]) >= 90
    if device is None:
        return torch.cuda.is_available() and _cuda_arch(torch.cuda.current_device()) >= 90
    if isinstance(device, int):
        return _cuda_arch(device) >= 90
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda":
        return False
    if device.index is not None:
        return _cuda_arch(device.index) >= 90
    return torch.cuda.is_available() and _cuda_arch(torch.cuda.current_device()) >= 90


PREFILL_CHUNK_BOUNDS = (4, 12, 16)

# Bounds are exclusive. The final row covers all larger batches.
_GDN_DECODE_SM80 = (
    (8, (32, 64, 4, 4)), (16, (64, 64, 1, 1)), (24, (64, 64, 1, 4)),
    (32, (64, 64, 1, 1)), (float("inf"), (64, 64, 1, 4)),
)
_GDN_FP32_DECODE_SM80 = (
    (8, (64, 16, 1, 2)), (16, (64, 64, 2, 2)), (24, (32, 64, 2, 2)),
    (32, (64, 16, 1, 2)), (65, (32, 64, 2, 2)), (float("inf"), (64, 64, 1, 4)),
)
_GDN_DECODE_SM90 = (
    (4, (128, 16, 1, 1)), (24, (64, 64, 2, 1)),
    (48, (64, 64, 2, 3)), (float("inf"), (64, 64, 1, 2)),
)
_GDN_FP32_DECODE_SM90 = (
    (8, (64, 16, 1, 4)), (16, (32, 32, 2, 4)),
    (24, (64, 32, 1, 2)), (float("inf"), (32, 64, 2, 3)),
)
_GDN_DECODE = (_GDN_DECODE_SM80, _GDN_DECODE_SM90)
_GDN_FP32_DECODE = (_GDN_FP32_DECODE_SM80, _GDN_FP32_DECODE_SM90)
_GDN_PREFILL_SM80 = {
    "output": (PREFILL_CHUNK_BOUNDS[0], dict(BK=32, BV=32, num_warps=2, num_stages=3),
               dict(BK=32, BV=64, num_warps=1, num_stages=3)),
    "kkt": (PREFILL_CHUNK_BOUNDS[1], dict(BK=32, num_warps=4, num_stages=3),
            dict(BK=32, num_warps=1, num_stages=3)),
    "solve": (PREFILL_CHUNK_BOUNDS[2], dict(DOT_PRECISION="ieee", num_warps=4, num_stages=2),
              dict(DOT_PRECISION="ieee", num_warps=1, num_stages=3)),
    "wy": (PREFILL_CHUNK_BOUNDS[2], dict(num_warps=4, num_stages=3), dict(num_warps=1, num_stages=3)),
}
_GDN_PREFILL_SM90 = {
    "output": (PREFILL_CHUNK_BOUNDS[0], dict(BK=64, BV=64, num_warps=4, num_stages=4),
               dict(BK=32, BV=64, num_warps=2, num_stages=3)),
    "kkt": (PREFILL_CHUNK_BOUNDS[1], dict(BK=64, num_warps=4, num_stages=4),
            dict(BK=32, num_warps=2, num_stages=2)),
    "solve": (PREFILL_CHUNK_BOUNDS[2], dict(DOT_PRECISION="ieee", num_warps=1, num_stages=4),
              dict(DOT_PRECISION="ieee", num_warps=1, num_stages=4)),
    "wy": (PREFILL_CHUNK_BOUNDS[2], dict(num_warps=1, num_stages=4), dict(num_warps=2, num_stages=4)),
}
_GDN_PREFILL = (_GDN_PREFILL_SM80, _GDN_PREFILL_SM90)


def gdn_prefill_chunk_bounds(*, device=None, arch=None):
    table = _GDN_PREFILL[is_sm90_or_newer(device, arch=arch)]
    return tuple(sorted({bound for bound, _, _ in table.values()}))


def prefill_config(stage, chunks, *, device=None, arch=None):
    table = _GDN_PREFILL[is_sm90_or_newer(device, arch=arch)]
    if stage not in table:
        raise ValueError(f"Unknown prefill stage: {stage}")
    bound, small, large = table[stage]
    return (small if chunks < bound else large).copy()


def _prefill_state_sm80(requests, chunk_size, fp32_gdn, chunks):
    if fp32_gdn and chunk_size == 16 and requests == 1 and 2 <= chunks <= 3:
        return dict(BV=32, num_warps=4, num_stages=2)
    tuned = chunk_size == 32
    return dict(BV=64 if tuned and requests >= 4 else 32,
                num_warps=4 if tuned else 2, num_stages=2)


def _prefill_state_sm90(requests, chunk_size, fp32_gdn, chunks):
    if requests == 1:
        return dict(BV=32, num_warps=4, num_stages=2)
    if chunks >= 128:
        return dict(BV=64, num_warps=4, num_stages=2)
    return dict(BV=32, num_warps=2, num_stages=2)


_GDN_PREFILL_STATE = (_prefill_state_sm80, _prefill_state_sm90)


def prefill_state_config(requests, chunk_size, *, fp32_gdn: bool = False, chunks: int = 0,
                         device=None, arch=None):
    select = _GDN_PREFILL_STATE[is_sm90_or_newer(device, arch=arch)]
    return select(requests, chunk_size, fp32_gdn, chunks)


def _bucket(rows, size):
    for upper, config in rows:
        if size < upper:
            return config
    return None


def decode_config(batch_size: int, *, device=None, arch=None) -> tuple[int, int, int, int]:
    return _bucket(_GDN_DECODE[is_sm90_or_newer(device, arch=arch)], batch_size)


def gdn_fp32_decode_config(batch_size: int, *, device=None, arch=None) -> tuple[int, int, int, int]:
    return _bucket(_GDN_FP32_DECODE[is_sm90_or_newer(device, arch=arch)], batch_size)


def gdn_generic_decode_config(batch_size, head_dim, *, eager, device=None, arch=None):
    # (small head threshold, small head BV, single-row BV, multi-row BV, eager/replay warps, stages)
    base = (128, 8, 16, 32, (1, 4), 3)
    threshold, small, single, multi, warps, stages = (base, base)[is_sm90_or_newer(device, arch=arch)]
    bv = small if head_dim < threshold else (single if batch_size == 1 else multi)
    return bv, warps[not eager], stages


_GDN_SLOTTED_DECODE = (((8, 1, 3), (32, 1, 3)), ((8, 1, 3), (32, 1, 3)))


def gdn_slotted_decode_config(*, slotted, device=None, arch=None):
    return _GDN_SLOTTED_DECODE[is_sm90_or_newer(device, arch=arch)][slotted]


def _clamp_tile(tile: int, dim: int) -> int:
    while dim > 0 and tile > dim and tile > 16:
        tile //= 2
    return tile


_MAMBA2_DECODE_SM80 = {
    True: ((192, (64, 16, 4, 2)), (1153, (32, 64, 2, 1)), (float("inf"), (128, 32, 1, 1))),
    False: ((192, (128, 16, 1, 1)), (385, (64, 32, 1, 1)), (1153, (64, 64, 1, 1)),
            (float("inf"), (256, 32, 2, 1))),
}
# Swept on A800-SXM4-80GB (sm_80) with Falcon-H1-34B (state_dim=256, head_dim=128); shared by 3B & 34B.
_MAMBA2_DECODE_SM80_D128 = (
    (33, (128, 16, 4, 1)), (65, (64, 16, 1, 4)), (129, (128, 32, 1, 1)),
    (257, (64, 64, 1, 1)), (513, (128, 32, 1, 2)), (769, (64, 64, 1, 4)),
    (float("inf"), (128, 32, 1, 3)),
)
# Swept on RTX PRO 6000 Blackwell (sm_120) with Falcon-H1-34B; shared across small/large models.
_MAMBA2_DECODE_SM90 = {
    True: (
        (17, (128, 16, 4, 1)), (33, (128, 32, 4, 1)), (65, (128, 64, 4, 2)),
        (129, (128, 32, 2, 2)), (257, (64, 64, 2, 3)), (769, (32, 64, 2, 1)),
        (float("inf"), (32, 64, 2, 4)),
    ),
    False: (
        (33, (256, 16, 1, 3)), (65, (256, 32, 2, 1)), (129, (256, 32, 4, 4)),
        (257, (64, 32, 1, 4)), (513, (64, 64, 1, 4)), (769, (32, 64, 1, 1)),
        (float("inf"), (64, 64, 1, 2)),
    ),
}

# Optional exact-shape SM90+ overrides (populated by sweeps/tests if needed).
_MAMBA2_SM90_DECODE = {}
_MAMBA2_SM90_PREFILL_STATE = {}
_MAMBA2_SM90_PREFILL_OUTPUT = {}
_MAMBA2_SM90_RESTORE = {}


def mamba2_decode_config(batch_size, heads, state_dim, head_dim, *, replay, device=None, arch=None):
    sm90 = is_sm90_or_newer(device, arch=arch)
    grid_heads = batch_size * heads
    if sm90:
        config = _bucket(_MAMBA2_SM90_DECODE.get((replay, state_dim, head_dim), ()), grid_heads)
        if config is None:
            config = _bucket(_MAMBA2_DECODE_SM90[replay], grid_heads)
        bk, bv, warps, stages = config
        return _clamp_tile(bk, state_dim), _clamp_tile(bv, head_dim), warps, stages
    if (state_dim, head_dim) == (256, 64):
        return _bucket(_MAMBA2_DECODE_SM80[replay], grid_heads)
    if replay and (state_dim, head_dim) == (256, 128):
        return _bucket(_MAMBA2_DECODE_SM80_D128, grid_heads)
    return _bucket(_GDN_DECODE_SM80, batch_size)


def mamba2_prefill_state_config(
    requests: int, chunk_size: int, state_dim: int, head_dim: int, heads: int = 0,
    *, chunks: int = 0, device=None, arch=None,
):
    sm90 = is_sm90_or_newer(device, arch=arch)
    if sm90:
        tuned = _MAMBA2_SM90_PREFILL_STATE.get((requests, chunk_size, chunks, heads, state_dim, head_dim))
        if tuned is not None:
            bk, k_tiles, bv, warps, stages = tuned
            return bk, k_tiles, dict(BV=bv, num_warps=warps, num_stages=stages)
        if requests == 1:
            bk, k_tiles, bv, warps, stages = 32, 1, 32, 8, 2
        elif chunks < 128:
            bk, k_tiles, bv, warps, stages = 64, 1, 64, 8, 2
        elif chunk_size >= 64:
            bk, k_tiles, bv, warps, stages = 64, 1, 64, 8, 3
        else:
            bk, k_tiles, bv, warps, stages = 64, 1, 64, 4, 2
        bk = _clamp_tile(bk, state_dim)
        bv = _clamp_tile(bv, head_dim)
        if state_dim > 0 and state_dim % (bk * k_tiles) != 0:
            k_tiles = 1
        return bk, k_tiles, dict(BV=bv, num_warps=warps, num_stages=stages)
    if (state_dim, head_dim) == (256, 64):
        if requests == 1 and chunk_size >= 32:
            return 32, 1, dict(BV=64, num_warps=8, num_stages=2)
        if requests == 1 and (heads == 0 or requests * heads < 48):
            return 32, 1, dict(BV=32, num_warps=8, num_stages=2)
        return 64, 1, dict(BV=32, num_warps=4, num_stages=3)
    if (state_dim, head_dim) == (256, 128):
        if requests == 1:
            return 32, 1, dict(BV=32, num_warps=4, num_stages=2)
        if chunk_size >= 64:
            return 64, 2, dict(BV=32, num_warps=2, num_stages=2)
        if chunk_size >= 32:
            return 64, 1, dict(BV=64, num_warps=8, num_stages=3)
        return 64, 1, dict(BV=64, num_warps=4, num_stages=3)
    return 64, (state_dim + 63) // 64, _prefill_state_sm80(requests, chunk_size, False, 0)


def mamba2_prefill_output_config(chunk_size: int, chunks: int, *, requests=0, heads=0,
                                 state_dim=0, head_dim=0, device=None, arch=None) -> dict[str, int]:
    if is_sm90_or_newer(device, arch=arch):
        tuned = _MAMBA2_SM90_PREFILL_OUTPUT.get((requests, chunk_size, chunks, heads, state_dim, head_dim))
        if tuned is not None:
            bk, bv, warps, stages = tuned
            return dict(BK=bk, BV=bv, num_warps=warps, num_stages=stages)
        if chunks < 4:
            bk, bv, warps, stages = 32, 32, 1, 4
        elif chunk_size <= 16 and 32 <= chunks < 128:
            bk, bv, warps, stages = 32, 128, 1, 2
        else:
            bk, bv, warps, stages = 32, 64, 2, 3
        return dict(BK=_clamp_tile(bk, state_dim), BV=_clamp_tile(bv, head_dim),
                    num_warps=warps, num_stages=stages)
    if head_dim >= 128:
        if chunks < 4:
            return dict(BK=32, BV=32, num_warps=1, num_stages=3)
        if chunk_size >= 64:
            return dict(BK=64, BV=128, num_warps=4, num_stages=3)
        if chunk_size <= 16 and chunks >= 16:
            return dict(BK=32, BV=128, num_warps=1, num_stages=3)
        if chunk_size >= 32 and chunks >= 128:
            return dict(BK=32, BV=128, num_warps=2, num_stages=4)
        return dict(BK=32, BV=64, num_warps=1, num_stages=3)
    if chunk_size >= 32 and chunks >= 128:
        return dict(BK=32, BV=64, num_warps=2, num_stages=4)
    return dict(BK=32, BV=64, num_warps=1, num_stages=3)


# (K tile, V tile, warps, minimum mean segments for the BF16-to-FP32 prefetch path)
_CONSTRUCTION = {
    "gdn": ((64, 64, 4, 8), (64, 64, 2, 4)),
    "mamba2": ((64, 32, 2, 8), (64, 64, 2, 8)),
}
_MAMBA2_SHORT_CONSTRUCTION = ((32, 64, 2, 8), (64, 64, 8, 8))


def construction_config(recurrent_type, *, layers=0, heads=0, state_dim=0, head_dim=0, tasks=0, segments=0,
                        device=None, arch=None):
    sm90 = is_sm90_or_newer(device, arch=arch)
    baseline = _CONSTRUCTION[recurrent_type][sm90]
    if recurrent_type == "mamba2":
        if sm90:
            override = _MAMBA2_SM90_RESTORE.get((layers, heads, state_dim, head_dim, tasks, segments))
            if override is not None:
                return override
        if tasks > 0 and segments <= tasks:
            return _MAMBA2_SHORT_CONSTRUCTION[sm90]
    return baseline


def construction_tiles(recurrent_type, *, layers, heads, state_dim, head_dim, device=None, arch=None):
    sm90 = is_sm90_or_newer(device, arch=arch)
    configs = [_CONSTRUCTION[recurrent_type][sm90]]
    if recurrent_type == "mamba2":
        configs.append(_MAMBA2_SHORT_CONSTRUCTION[sm90])
        if sm90:
            shape = (layers, heads, state_dim, head_dim)
            configs.extend(config for key, config in _MAMBA2_SM90_RESTORE.items() if key[:4] == shape)
    return {config[:3] for config in configs}
