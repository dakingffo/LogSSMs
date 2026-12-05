PREFILL_CHUNK_BOUNDS = (4, 12, 16)


def prefill_config(stage, chunks):
    output, kkt, solve = PREFILL_CHUNK_BOUNDS
    if stage == "output":
        return dict(BK=32, BV=32 if chunks < output else 64,
                    num_warps=2 if chunks < output else 1, num_stages=3)
    if stage == "kkt":
        return dict(BK=32, num_warps=4 if chunks < kkt else 1, num_stages=3)
    if stage == "solve":
        return dict(DOT_PRECISION="ieee", num_warps=4 if chunks < solve else 1,
                    num_stages=2 if chunks < solve else 3)
    if stage == "wy":
        return dict(num_warps=4 if chunks < solve else 1, num_stages=3)
    raise ValueError(f"Unknown prefill stage: {stage}")


def prefill_state_config(requests, chunk_size, *, fp32_gdn: bool = False, chunks: int = 0):
    if fp32_gdn and chunk_size == 16 and requests == 1 and 2 <= chunks <= 3:
        return dict(BV=32, num_warps=4, num_stages=2)
    tuned = chunk_size == 32
    return dict(BV=64 if tuned and requests >= 4 else 32,
                num_warps=4 if tuned else 2, num_stages=2)


def decode_config(batch_size: int) -> tuple[int, int, int, int]:
    if batch_size < 8:
        return 32, 64, 4, 4
    if batch_size < 16:
        return 64, 64, 1, 1
    if batch_size < 24:
        return 64, 64, 1, 4
    if batch_size < 32:
        return 64, 64, 1, 1
    return 64, 64, 1, 4


def gdn_fp32_decode_config(batch_size: int) -> tuple[int, int, int, int]:
    if batch_size < 8:
        return 64, 16, 1, 2
    if batch_size < 16:
        return 64, 64, 2, 2
    if batch_size < 24:
        return 32, 64, 2, 2
    if batch_size < 32:
        return 64, 16, 1, 2
    if batch_size <= 64:
        return 32, 64, 2, 2
    return decode_config(batch_size)


def mamba2_decode_config(batch_size, heads, state_dim, head_dim, *, replay):
    if (state_dim, head_dim) == (256, 64):
        grid_heads = batch_size * heads
        if replay:
            if grid_heads < 192:
                return 64, 16, 4, 2
            if grid_heads <= 1152:
                return 32, 64, 2, 1
            return 128, 32, 1, 1
        if grid_heads < 192:
            return 128, 16, 1, 1
        if grid_heads <= 384:
            return 64, 32, 1, 1
        if grid_heads <= 1152:
            return 64, 64, 1, 1
        return 256, 32, 2, 1
    return decode_config(batch_size)


def mamba2_prefill_state_config(
    requests: int, chunk_size: int, state_dim: int, head_dim: int, heads: int = 0,
):
    if (state_dim, head_dim) == (256, 64):
        if requests == 1 and chunk_size >= 32:
            return 32, 1, dict(BV=64, num_warps=8, num_stages=2)
        if requests == 1 and (heads == 0 or requests * heads < 48):
            return 32, 1, dict(BV=32, num_warps=8, num_stages=2)
        return 64, 1, dict(BV=32, num_warps=4, num_stages=3)
    k_blocks = (state_dim + 63) // 64
    return 64, k_blocks, prefill_state_config(requests, chunk_size)


def mamba2_prefill_output_config(chunk_size: int, chunks: int) -> dict[str, int]:
    if chunk_size >= 32 and chunks >= 128:
        return dict(BK=32, BV=64, num_warps=2, num_stages=4)
    return dict(BK=32, BV=64, num_warps=1, num_stages=3)
