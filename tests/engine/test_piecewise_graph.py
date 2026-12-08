from types import SimpleNamespace

import pytest
import torch

from logssms.core import Batch, Context, set_global_ctx
from logssms.engine.piecewise_graph import PiecewiseGraphRunner, piecewise_token_buckets
from logssms.distributed import DistributedInfo, tp_override
from logssms.layers.piecewise import graph_piece
from tests.utils import clear_global_ctx


@pytest.fixture(autouse=True)
def single_rank():
    with tp_override(DistributedInfo(rank=0, size=1)):
        yield


def test_piecewise_buckets_cover_budget_without_dense_capture():
    expected = ([1, 2, 4, 8, 16, 32]
                + list(range(64, 257, 32))
                + list(range(320, 513, 64))
                + list(range(640, 1025, 128))
                + list(range(1280, 2049, 256)))
    assert piecewise_token_buckets(8192) == expected
    assert len(expected) == 25
    assert piecewise_token_buckets(0) == []
    assert piecewise_token_buckets(1) == [1]
    assert piecewise_token_buckets(97)[-2:] == [96, 97]
    assert piecewise_token_buckets(600)[-2:] == [512, 600]


@pytest.mark.parametrize("budget", [1, 16, 31, 32, 33, 1023, 1024, 1025, 1536, 2048, 2049, 4096, 8192])
def test_prefill_buckets_respect_boundaries_and_exact_budget(budget):
    buckets = piecewise_token_buckets(budget)
    assert buckets == sorted(set(buckets))
    assert buckets[0] == 1 and buckets[-1] == min(budget, 2048)
    for previous, current in zip(buckets, buckets[1:]):
        step = 32 if current <= 256 else 64 if current <= 512 else 128 if current <= 1024 else 256
        assert 0 < current - previous <= step
        if current == min(budget, 2048):
            continue
        assert current <= 32 or current % step == 0


def test_piecewise_accepts_shared_pool_and_drops_its_reference():
    model = SimpleNamespace(model=SimpleNamespace(layers=SimpleNamespace(op_list=[])))
    pool = (1, 2)
    runner = PiecewiseGraphRunner(model, 1024, None, pool=pool)
    assert runner.pool is pool
    runner.destroy_cuda_graphs()
    assert runner.pool is None


def test_piecewise_upper_tier_replay_bounds_and_empty_capture():
    model = SimpleNamespace(model=SimpleNamespace(layers=SimpleNamespace(op_list=[])))
    runner = PiecewiseGraphRunner(model, 2048, None, min_tokens=1025)
    assert runner.buckets == [1280, 1536, 1792, 2048]
    runner.graphs = {object(): object()}
    batch = Batch([], "prefill")
    for tokens in (1024, 1025, 1280, 2048, 2049):
        batch.input_ids = torch.empty(tokens, dtype=torch.int32)
        assert runner.can_use_cuda_graph(batch) == (1025 <= tokens <= 2048)
    assert runner.token_bucket(1025) == 1280

    empty = PiecewiseGraphRunner(model, 1024, None, min_tokens=1025)
    assert empty.buckets == [] and empty.graphs == {}
    assert not empty.can_use_cuda_graph(batch)


class _Layer:
    def __init__(self, weight, index):
        self.weight, self.index = weight, index

    @graph_piece
    def prepare(self, x, residual, positions):
        residual = x if residual is None else x + residual
        return residual @ self.weight.T + positions[:, None], residual

    @graph_piece
    def finish(self, x, residual):
        return torch.tanh(x @ self.weight), residual

    def piecewise_graph_pieces(self):
        sample = self.weight.new_empty((1, self.weight.shape[1]))
        positions = torch.empty(1, device=self.weight.device, dtype=torch.int32)
        return [
            (self.prepare, (sample, None if self.index == 0 else sample, positions),
             ("hidden", "residual", "positions"), ("projection", "residual")),
            (self.finish, (sample, sample), ("attention_output", "residual"),
             ("hidden", "residual")),
        ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("max_tokens", [128, 1024])
def test_piece_replay_handles_padding_shared_pool_and_changed_metadata(max_tokens):
    torch.manual_seed(77)
    layers = [_Layer(torch.randn(16, 16, device="cuda") * 0.03, i) for i in range(3)]
    model = SimpleNamespace(model=SimpleNamespace(layers=SimpleNamespace(op_list=layers)))
    ctx = Context(64)
    clear_global_ctx()
    set_global_ctx(ctx)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    runner = PiecewiseGraphRunner(model, max_tokens, stream)
    ctx.piecewise_graph_runner = runner
    try:
        def forward(x, positions, phase, enabled):
            runner.enabled = enabled
            batch = Batch([], phase)
            batch.input_ids = torch.zeros(len(x), device="cuda", dtype=torch.int32)
            with ctx.forward_batch(batch):
                residual = None
                for layer in layers:
                    h, residual = layer.prepare(x, residual, positions)
                    # Dynamic attention stand-in uses only REAL token rows.
                    assert h.shape[0] == len(x)
                    h = h + torch.sin(h)
                    x, residual = layer.finish(h, residual)
                return x.clone(), residual.clone()

        counts = [65, 97, 2, 128, 67, 1]
        if max_tokens > 512:
            counts.extend([513, 577, 1023, 33])
        for tokens in counts:
            x = torch.randn(tokens, 16, device="cuda")
            positions = torch.arange(tokens, device="cuda", dtype=torch.int32) % 7
            expected = forward(x, positions, "prefill", False)
            for phase in ("prefill", "mixed"):
                before = runner.replays
                actual = forward(x, positions, phase, True)
                if phase == "mixed":
                    assert runner.replays == before
                for tensor, reference in zip(actual, expected):
                    torch.testing.assert_close(tensor, reference, rtol=1e-4, atol=1e-5)
        replay_count = runner.replays
        forward(x, positions, "decode", True)
        assert runner.replays == replay_count
        batch = Batch([], "prefill")
        batch.input_ids = torch.empty(max_tokens + 1, device="cuda")
        assert not runner.can_use_cuda_graph(batch)
        batch.input_ids = batch.input_ids[:64]
        batch.hidden_captor = object()
        assert not runner.can_use_cuda_graph(batch)
        assert runner.padded_tokens > 0
    finally:
        runner.destroy_cuda_graphs()
        clear_global_ctx()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_layers", [1, 3])
def test_qwen_full_attention_piece_keeps_fused_kv_writes_outside_graph(num_layers):
    from logssms.cache.radix.mha_pool import MHAKVCachePool
    from logssms.models.qwen3_next import Qwen3NextDecoderLayer
    from logssms.utils import torch_dtype

    torch.manual_seed(43)
    rotary = SimpleNamespace(rotary_dim=32, max_position=256, base=10000.0, scaling=None)
    config = SimpleNamespace(
        layer_types=["full_attention"] * num_layers, hidden_size=128, head_dim=64,
        num_qo_heads=4, num_kv_heads=2, rotary_config=rotary, rms_norm_eps=1e-6,
        intermediate_size=256, hidden_act="silu", use_moe=lambda _: False,
    )
    with torch.device("cuda"), torch_dtype(torch.bfloat16):
        layers = [Qwen3NextDecoderLayer(config, i) for i in range(num_layers)]
    for layer in layers:
        for weight in layer.state_dict().values():
            weight.normal_(std=0.05)
    model = SimpleNamespace(model=SimpleNamespace(layers=SimpleNamespace(op_list=layers)))
    ctx = Context(16)
    ctx.kv_cache = MHAKVCachePool(2, num_layers, 64, 8, 16, torch.bfloat16, torch.device("cuda"))
    ctx.kv_cache._kv_buffer.fill_(7.0)

    class Backend:
        def forward(self, q, layer_id, batch):
            return q

    ctx.attn_backend = Backend()
    clear_global_ctx()
    set_global_ctx(ctx)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    runner = PiecewiseGraphRunner(model, 64, stream)
    ctx.piecewise_graph_runner = runner
    try:
        # Capturing pure projection/MLP pieces must not mutate persistent cache.
        assert (ctx.kv_cache._kv_buffer == 7.0).all()
        for tokens in (3, 17, 33, 1):
            hidden = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
            batch = Batch([], "prefill")
            batch.input_ids = torch.zeros(tokens, device="cuda", dtype=torch.int32)
            batch.positions = torch.arange(tokens, device="cuda", dtype=torch.int32) + 7
            batch.out_loc = torch.arange(tokens, device="cuda", dtype=torch.int32) + 19
            def forward(enabled):
                runner.enabled = enabled
                ctx.kv_cache._kv_buffer.fill_(7.0)
                with ctx.forward_batch(batch):
                    if enabled:
                        output = runner.forward_layers(hidden.clone(), batch.positions)
                    else:
                        output = (hidden.clone(), None)
                        for layer in layers:
                            output = layer.forward(*output, batch.positions)
                return tuple(x.clone() for x in output), ctx.kv_cache._kv_buffer.clone()
            expected, expected_cache = forward(False)
            actual, actual_cache = forward(True)
            for tensor, reference in zip(actual, expected):
                torch.testing.assert_close(tensor, reference, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(actual_cache, expected_cache, rtol=2e-2, atol=2e-2)
        assert runner.replays == (num_layers + 1) * 4 and runner.padded_tokens > 0
    finally:
        runner.destroy_cuda_graphs()
        clear_global_ctx()
