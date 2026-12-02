import pytest
import torch
import torch.nn.functional as F

from logssms.cache.logstate.layout import LOG_STATE_REPLAY_WINDOW
from logssms.cache.radix.state_pool import LinearStatePool
from logssms.cache.logstate.frame_pool import MHALogStatePool
from logssms.kernel.linear_attention.vendor.fla.mamba2 import (
    prepare_mamba2, mamba2_prefill_from_conv, mamba2_decode_to_logstate, mamba2_decode_to_slots,
)
from logssms.kernel.linear_attention.conv_decode import conv_decode
from logssms.layers.mamba2 import Mamba2Config
from logssms.kernel.linear_attention.vendor.fla import ChunkLogIO, ChunkStateIO
from logssms.layers.linear_attention_backend.standard import PackedLinearIndices


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("tokens,heads,groups,state_dim", [
    (7, 6, 2, 64), (1025, 6, 2, 128), (4097, 24, 1, 256),
])
def test_prepare_mamba2_returns_packed_views_and_rounded_values(tokens, heads, groups, state_dim):
    torch.manual_seed(23)
    config = Mamba2Config(heads, groups, 64, state_dim, 3, 0, dt_scale=0.6)
    xbc = torch.randn(tokens, config.conv_dim, device="cuda", dtype=torch.bfloat16)
    dt = (torch.randn(tokens, heads * 2, device="cuda", dtype=xbc.dtype) * 12)[:, ::2]
    A = torch.randn(heads, device="cuda")
    bias = torch.randn(heads, device="cuda", dtype=xbc.dtype)
    keys, queries, values, decay = prepare_mamba2(xbc, dt, A, bias, config)
    x, b, c = xbc.split((config.value_dim, groups * state_dim, groups * state_dim), -1)
    for view, source in ((keys, b), (queries, c)):
        assert view.data_ptr() == source.data_ptr()
        torch.testing.assert_close(view.flatten(1), source, rtol=0, atol=0)
    step = F.softplus((dt * config.dt_scale).float() + bias.float())
    expected = (x.unflatten(-1, (heads, config.head_dim)).float() * step[..., None]).to(x.dtype)
    torch.testing.assert_close(values, expected, rtol=8e-3, atol=1e-7)
    torch.testing.assert_close(decay, -A.exp() * step, rtol=2e-6, atol=1e-7)


def reference(xbc, dt, A, bias, D, config, initial):
    x, b, c = xbc.float().split(
        [config.value_dim, config.num_groups * config.state_dim, config.num_groups * config.state_dim], -1,
    )
    b = b.reshape(-1, config.num_groups, config.state_dim).repeat_interleave(config.num_heads // config.num_groups, 1)
    c = c.reshape(-1, config.num_groups, config.state_dim).repeat_interleave(config.num_heads // config.num_groups, 1)
    x = x.reshape(-1, config.num_heads, config.head_dim)
    dt = F.softplus(dt.float() + bias.float())
    state = initial.float()
    outputs, states = [], []
    for t in range(len(xbc)):
        state = state * (-A.float().exp() * dt[t]).exp()[:, None, None]
        update = (x[t] * dt[t, :, None]).to(xbc.dtype).float()
        state = state + b[t, :, :, None] * update[:, None, :]
        outputs.append((state * c[t, :, :, None]).sum(1) + D.float()[:, None] * x[t])
        states.append(state.clone())
    return torch.stack(outputs), torch.stack(states)


@pytest.mark.parametrize("state_dim,groups,chunk", [(32, 1, 16), (128, 2, 32), (256, 1, 32), (256, 1, 64)])
def test_packed_mamba2_prefill_matches_recurrence(state_dim, groups, chunk):
    torch.manual_seed(14)
    config = Mamba2Config(4, groups, 64, state_dim, 3, 0)
    lengths = [45, 71]
    xbc = torch.randn(sum(lengths), config.conv_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    dt = torch.randn(sum(lengths), 4, device="cuda", dtype=torch.bfloat16) - 2
    A, bias, D = (torch.randn(4, device="cuda") * 0.1 for _ in range(3))
    initial = torch.randn(2, 4, state_dim, 64, device="cuda", dtype=xbc.dtype) * 0.1
    indices = PackedLinearIndices.from_lengths(lengths, xbc.device, chunk)
    count = len(indices.chunk_indices)
    storage = torch.zeros(count + 2, 1, 4, state_dim, 64, device="cuda", dtype=xbc.dtype)
    storage[:2, 0] = initial
    reads = torch.arange(2, device="cuda", dtype=torch.int32)
    writes = torch.arange(2, count + 2, device="cuda", dtype=torch.int32)
    out = torch.empty(sum(lengths) + 1, 4, 64, dtype=xbc.dtype, device=xbc.device)
    out[0].fill_(42)
    actual = mamba2_prefill_from_conv(xbc, dt, A, bias, D, config,
                                     ChunkStateIO(storage, reads, writes), indices, chunk,
                                     out=out[1:])
    assert actual.data_ptr() == out[1:].data_ptr()
    assert (out[0] == 42).all()
    states = storage[2:, 0]
    final = states.index_select(0, indices.endings)
    begin, ch = 0, 0
    for i, length in enumerate(lengths):
        expected, snapshots = reference(xbc[begin:begin+length], dt[begin:begin+length], A, bias, D, config, initial[i])
        torch.testing.assert_close(actual[begin:begin+length].float(), expected, atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(final[i].float(), snapshots[-1], atol=2e-3, rtol=2e-2)
        for end in list(range(chunk, length, chunk)) + [length]:
            torch.testing.assert_close(states[ch].float(), snapshots[end-1], atol=2e-3, rtol=2e-2)
            ch += 1
        begin += length


def make_logstate(config, batch_size=2, granularity=32):
    pool = MHALogStatePool(
        num_frames=max(256, 32 * batch_size), page_size=64, granularity=granularity,
        num_attention_layers=1, num_kv_heads=2, head_dim=128,
        num_linear_layers=1, num_key_heads=config.num_groups,
        num_value_heads=config.num_heads, head_k_dim=config.state_dim,
        head_v_dim=config.head_dim, conv_dim=config.conv_dim, state_len=3,
        device=torch.device("cuda"), dtype=torch.bfloat16, recurrent_type="mamba2",
    )
    reservation = pool.reserve(logs=batch_size, works=2 * batch_size)
    assert reservation is not None
    return pool, reservation


def test_mamba2_packed_prefill_writes_exact_log_bytes():
    from logssms.kernel.linear_attention.logstate import store_log_states

    torch.manual_seed(81)
    config = Mamba2Config(4, 1, 64, 256, 3, 0, dt_scale=.6)
    pool, (_, logs, works) = make_logstate(config)
    lengths = [19, 42]
    indices = PackedLinearIndices.from_lengths(lengths, pool.device, 32)
    slots = torch.tensor([logs[0]] * 19 + [logs[1]] * 42, device=pool.device, dtype=torch.int32)
    slots[3:8] = -1
    pos = torch.cat([torch.arange(n, device=pool.device) for n in lengths]).int()
    # Both XBC and the time steps have nontrivial token strides.
    raw = torch.randn(sum(lengths), config.conv_dim + 8, dtype=pool.dtype, device=pool.device)
    xbc, dt = raw[:, :config.conv_dim], raw[:, config.conv_dim::2]
    a, bias, d = (torch.randn(4, device=pool.device) for _ in range(3))
    reads = torch.tensor(works[:2], device=pool.device, dtype=torch.int32)
    writes = torch.full((len(indices.chunk_indices),), -1, device=pool.device, dtype=torch.int32)
    io = ChunkStateIO(pool.storage.view(pool.state_dtype), reads, writes,
                      payload_frames=pool.payload_frame_table, frame_bytes=pool.frame_bytes,
                      head_payload_bytes=pool.head_payload_bytes, granularity=32)
    pool.storage.zero_()
    keys, _, values, decay = prepare_mamba2(xbc, dt, a, bias, config)
    active = slots >= 0
    store_log_states(pool, slots[active], pos[active], keys[active], values[active], decay[active], 0)
    expected = pool.storage.clone()
    pool.storage.zero_()
    mamba2_prefill_from_conv(
        xbc, dt, a, bias, d, config, io, indices, 32,
        log_io=ChunkLogIO(slots, pos, pool.decay_frame_table, None, 64, pool.layout.log_decay_bytes, 1),
    )
    torch.testing.assert_close(pool.storage, expected, rtol=0, atol=0)


def test_mamba2_replay_flush_matches_eager_state():
    torch.manual_seed(29)
    config = Mamba2Config(4, 2, 64, 256, 3, 0)
    pool, (_, log_ids, work_ids) = make_logstate(config)
    log_slots = torch.tensor(log_ids, device="cuda", dtype=torch.int32)
    work_slots = torch.tensor(work_ids[:2], device="cuda", dtype=torch.int32)
    initial = torch.randn(1, 4, 256, 64, device="cuda", dtype=pool.state_dtype) * 0.05
    pool.write_states(work_slots, 0, initial.expand(2, -1, -1, -1).contiguous())
    position = torch.zeros(1, device="cuda", dtype=torch.int32)
    counts = torch.zeros_like(position)
    dt = torch.randn(1, 4, device="cuda", dtype=pool.dtype) - 2
    A, bias, D = (torch.randn(4, device="cuda") * 0.1 for _ in range(3))
    window = LOG_STATE_REPLAY_WINDOW
    for step in range(2 * window):
        xbc = torch.randn(1, config.conv_dim, device="cuda", dtype=pool.dtype) * 0.1
        position.fill_(step)
        counts.fill_(step % window)
        replay, eager = (
            mamba2_decode_to_logstate(
                xbc, dt, A, bias, D, config, pool, work_slots[i:i+1], log_slots[i:i+1],
                position, counts, eager=use_eager,
            )
            for i, use_eager in enumerate((False, True))
        )
        torch.testing.assert_close(replay, eager, rtol=4e-2, atol=2e-3)
        if (step + 1) % window == 0:
            saved, eager_state = pool.read_states(work_slots, 0).unbind(0)
            torch.testing.assert_close(saved, eager_state, rtol=4e-2, atol=2e-3)


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("batch_size,state_dim,groups,granularity", [
    (2, 128, 1, 32), (8, 128, 1, 32), (16, 128, 1, 32),
    (24, 128, 1, 32), (32, 128, 1, 32), (64, 128, 1, 32),
    (2, 256, 1, 16), (32, 256, 1, 32), (2, 256, 1, 64), (2, 128, 2, 32),
])
def test_mamba2_logstate_replay_and_graph_match_standard(eager, batch_size, state_dim, groups, granularity):
    torch.manual_seed(31)
    config = Mamba2Config(4, groups, 64, state_dim, 3, 0)
    pool, reservation = make_logstate(config, batch_size, granularity)
    log_slots = torch.tensor(reservation[1], device="cuda", dtype=torch.int32)
    work = torch.tensor(reservation[2][:batch_size], device="cuda", dtype=torch.int32)
    bases = torch.tensor(reservation[2][batch_size:], device="cuda", dtype=torch.int32)
    zeros = torch.zeros(batch_size, device="cuda", dtype=torch.int32)
    pos, counts = zeros.clone(), zeros.clone()
    initial = torch.randn(batch_size, 4, state_dim, 64, device="cuda", dtype=pool.dtype) * 0.05
    pool.write_states(work, 0, initial)
    pool.write_states(bases, 0, initial)
    projected = torch.empty(batch_size, config.value_dim + config.conv_dim + config.num_heads,
                            device="cuda", dtype=pool.dtype)
    xbc = projected[:, config.value_dim:config.value_dim + config.conv_dim].normal_(std=0.1)
    dt = torch.randn(batch_size, 4, device="cuda", dtype=pool.dtype) - 2
    A, bias, D = (torch.randn(4, device="cuda") * 0.1 for _ in range(3))
    def forward():
        return mamba2_decode_to_logstate(
            xbc, dt, A, bias, D, config, pool, work, log_slots, pos, counts, eager=eager,
        )
    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward()
    pool.write_states(work, 0, initial)
    expected_state = initial.float()
    log_state = initial.float().clone()
    last_work = pool.read_states(work, 0).clone()
    for step in range(32):
        xbc.normal_(std=0.1)
        pos.fill_(step)
        counts.fill_(step % 16)
        graph.replay()
        for req in range(batch_size):
            expected, states = reference(xbc[req:req+1], dt[req:req+1], A, bias, D, config, expected_state[req])
            expected_state[req] = states[-1]
            _, logged = reference(xbc[req:req+1], dt[req:req+1], A, bias, D, config, log_state[req])
            log_state[req] = logged[-1]
            torch.testing.assert_close(actual[req].float(), expected[0], atol=4e-3, rtol=4e-2)
        if eager or (step + 1) % 16 == 0:
            saved = pool.read_states(work, 0)
            torch.testing.assert_close(saved.float(), expected_state, atol=2e-3, rtol=4e-2)
            expected_state = saved.float()
            last_work = saved.clone()
        else:
            torch.testing.assert_close(pool.read_states(work, 0), last_work, atol=0, rtol=0)
    # Generic affine reconstruction must also work for Mamba2 logs, not just GDN.
    pool.kernels.restore(pool, [(base, [(slot, 0, 32)], out)
                               for base, slot, out in zip(reservation[2][batch_size:], reservation[1], reservation[2][:batch_size])])
    torch.testing.assert_close(pool.read_states(work, 0).float(), log_state, atol=2e-3, rtol=2e-2)


def test_mamba2_decode_uses_different_read_and_write_slots():
    torch.manual_seed(8)
    config = Mamba2Config(4, 2, 64, 128, 3, 0)
    pool = LinearStatePool(4, 1, config.conv_dim, 4, 4, 128, 64, torch.device("cuda"), torch.bfloat16)
    pool.recurrent_state.normal_(std=0.1)
    original = pool.recurrent_state.clone()
    read = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    write = torch.tensor([2, 3], device="cuda", dtype=torch.int64)
    xbc = torch.randn(2, config.conv_dim, device="cuda", dtype=pool.dtype) * 0.1
    dt = torch.randn(2, 4, device="cuda", dtype=pool.dtype) - 2
    A, bias, D = (torch.randn(4, device="cuda") * 0.1 for _ in range(3))
    actual = mamba2_decode_to_slots(
        xbc, dt, A, bias, D, config, pool.recurrent_state, read, write,
    )
    for req in range(2):
        expected, states = reference(xbc[req:req+1], dt[req:req+1], A, bias, D, config, original[req, 0])
        torch.testing.assert_close(actual[req].float(), expected[0], atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(pool.recurrent_state[req+2, 0].float(), states[-1], atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(pool.recurrent_state[:2], original[:2])


def test_mamba2_conv_decode_bias_and_snapshot():
    config = Mamba2Config(4, 1, 64, 128, 3, 0)
    pool = LinearStatePool(4, 1, config.conv_dim, 4, 4, 128, 64, torch.device("cuda"), torch.bfloat16)
    pool.conv_state.normal_(std=0.1)
    read = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    write = torch.tensor([2, 3], device="cuda", dtype=torch.int64)
    x = torch.randn(2, config.conv_dim, device="cuda", dtype=pool.dtype)
    weight = torch.randn(config.conv_dim, 1, 4, device="cuda", dtype=pool.dtype) * 0.1
    bias = torch.randn(config.conv_dim, device="cuda", dtype=pool.dtype) * 0.1
    conv_input = torch.cat((pool.conv_state[:2, 0], x.unsqueeze(-1)), -1)
    expected = F.silu(F.conv1d(conv_input, weight, bias, groups=config.conv_dim)).squeeze(-1)
    actual = conv_decode(x, weight, config, bias=bias, round_conv=True,
                         read_slots=read, write_slots=write, standard_state=pool.conv_state)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(pool.conv_state[2:, 0], conv_input[:, :, -3:])


def test_mamba2_asymmetric_logs_materialize_without_losing_key_rows():
    from logssms.kernel.linear_attention.logstate import store_log_states

    torch.manual_seed(52)
    pool = MHALogStatePool(
        num_frames=64, page_size=64, granularity=32,
        num_attention_layers=1, num_kv_heads=1, head_dim=256,
        num_linear_layers=2, num_key_heads=1, num_value_heads=2,
        head_k_dim=256, head_v_dim=64, conv_dim=640, state_len=3,
        device=torch.device("cuda"), dtype=torch.bfloat16, recurrent_type="mamba2",
    )
    _, logs, works = pool.reserve(logs=2, works=1)
    expected = torch.zeros(2, 2, 256, 64, device="cuda")
    slots = torch.tensor(logs, device="cuda", dtype=torch.int32).repeat_interleave(64)
    offsets = torch.arange(128, device="cuda", dtype=torch.int32) % 64
    for layer in range(2):
        key = torch.randn(128, 1, 256, device="cuda", dtype=pool.dtype).repeat_interleave(2, 1) * 0.1
        value = torch.randn(128, 2, 64, device="cuda", dtype=pool.dtype) * 0.1
        decay = torch.empty(128, 2, device="cuda").uniform_(-0.1, -0.01)
        store_log_states(pool, slots, offsets, key, value, decay, layer)
        for t in range(128):
            expected[layer] *= decay[t].exp()[:, None, None]
            expected[layer] += key[t].float()[:, :, None] * value[t].float()[:, None, :]
    pool.kernels.restore(pool, [(None, [(slot, 0, 64) for slot in logs], works[0])])
    pool.materialize_groups([tuple(logs)], [works[0]])
    actual = torch.stack([pool.read_states(torch.tensor([logs[-1]], device="cuda"), layer)[0]
                          for layer in range(2)])
    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=3e-2)
