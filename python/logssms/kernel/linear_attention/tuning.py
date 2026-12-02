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
        # Split V for small grids, keeping at least 16 columns for replay's
        # tensor-core dot. Slotted/eager updates can reduce all K in one tile.
        bv = 16 if batch_size * heads < 256 else 32
        return (64 if replay else 256), bv, 4, 1
    return decode_config(batch_size)
