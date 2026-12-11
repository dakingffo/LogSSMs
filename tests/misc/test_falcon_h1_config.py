import pytest
import torch
import subprocess
import sys
import json
from transformers import FalconH1Config as HFFalconH1Config

from logssms.distributed import DistributedCommunicator, DistributedInfo, tp_override
from logssms.layers.linear import LinearRowParallel
from logssms.models import make_model_config
from logssms.models.falcon_h1 import FalconH1Config
from logssms.layers.linear_attention_backend import make_linear_attention_backend, Mamba2Backend, Mamba2LogStateBackend
from logssms.cache.logstate.layout import LogStateSlotLayout
from logssms.server.args import parse_args
from logssms.utils import load_model_config


def raw_config():
    return HFFalconH1Config(
        architectures=["FalconH1ForCausalLM"], hidden_size=256,
        intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=64, vocab_size=128,
        mamba_d_ssm=256, mamba_n_heads=8, mamba_d_head=32,
        mamba_d_state=64, mamba_n_groups=1, mamba_d_conv=4,
        mamba_rms_norm=True, max_position_embeddings=512,
    )


def test_server_import_keeps_cuda_uninitialized():
    subprocess.run([
        sys.executable, "-c",
        "import torch; import logssms.server.launch; assert not torch.cuda.is_initialized()",
    ], check=True, timeout=60)


@pytest.mark.parametrize("cache_type", ["logstate", "marconi"])
def test_hf_overrides_extend_falcon_context(cache_type, tmp_path):
    raw_config().save_pretrained(tmp_path)
    config_file = tmp_path / "config.json"
    original = config_file.read_bytes()
    argv = ["--model", str(tmp_path), "--dummy-weight", "--cache-type", cache_type]
    args = parse_args([*argv, "--hf-overrides", '{"max_position_embeddings":262144}'])

    assert args.pretrained_config.max_position_embeddings == 262144
    assert args.model_config.rotary_config.max_position == args.max_seq_len == 262144
    assert parse_args(argv).max_seq_len == 512
    assert config_file.read_bytes() == original


@pytest.mark.parametrize("value", ["{", "null", "[]"])
def test_hf_overrides_requires_json_object(value, capsys):
    with pytest.raises(SystemExit, match="2"):
        parse_args(["--model", "unused", "--hf-overrides", value])
    assert "argument --hf-overrides" in capsys.readouterr().err


def test_hf_overrides_merge_nested_config(tmp_path):
    original = {"model_type": "unregistered", "text_config": {
        "max_position_embeddings": 1024, "hidden_size": 256,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000},
    }}
    (tmp_path / "config.json").write_text(json.dumps(original))
    overrides = {"text_config": {"max_position_embeddings": 2048,
                                 "rope_parameters": {"rope_theta": 50000}}}

    config = load_model_config(str(tmp_path), hf_overrides=overrides)
    assert config.text_config.max_position_embeddings == 2048
    assert config.text_config.hidden_size == 256
    assert config.text_config.rope_parameters == {"rope_type": "default", "rope_theta": 50000}
    assert load_model_config(str(tmp_path)).text_config.max_position_embeddings == 1024


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_falcon_parallel_hybrid_cache_spec(tp):
    config = make_model_config(raw_config())
    assert isinstance(config, FalconH1Config)
    spec = config.make_linear_cache_spec(tp)
    assert config.num_attention_layers == config.num_linear_layers == config.num_layers == 2
    assert spec.recurrent_type == "mamba2"
    assert spec.state_shape == (8 // tp, 64, 32)
    assert spec.num_groups == 1
    assert spec.conv_shape == (256 // tp + 128, 3)
    assert isinstance(make_linear_attention_backend("radix", recurrent_type="mamba2"), Mamba2Backend)
    assert isinstance(make_linear_attention_backend("logstate", recurrent_type="mamba2"), Mamba2LogStateBackend)


@pytest.mark.parametrize("kind,widths", [("in_proj.weight", [256, 256, 64, 64, 8]),
                                        ("conv1d.weight", [256, 64, 64]),
                                        ("conv1d.bias", [256, 64, 64])])
def test_falcon_tp_preserves_replicated_bc_and_shards_each_region(kind, widths):
    config = make_model_config(raw_config())
    shape = (sum(widths), 5) if kind.endswith("weight") else (sum(widths),)
    weight = torch.arange(torch.tensor(shape).prod()).reshape(shape)
    parts = weight.split(widths, 0)
    for rank in range(2):
        local = config.shard_weight("model.layers.0.mamba." + kind, weight, rank, 2)
        replicate = [False, False, True, True, False] if len(widths) == 5 else [False, True, True]
        expected = torch.cat([part if rep else part.chunk(2, 0)[rank]
                              for part, rep in zip(parts, replicate)], 0)
        torch.testing.assert_close(local, expected)


def test_mamba2_asymmetric_work_stride_and_shared_key_log_size():
    layout = LogStateSlotLayout(64, 24, 1, 48, 256, 64, 3584, 3, torch.bfloat16, 32)
    frame_bytes = 2 * 24 * 64 * 2 * 128 * 2
    stride = layout.head_payload_bytes(frame_bytes)
    assert stride == layout.head_recurrent_state_bytes == 32768
    assert frame_bytes % stride == 0
    assert layout.log_payload_bytes == 24 * (layout.head_log_key_bytes + 48 * layout.head_log_value_bytes)


def test_falcon_row_parallel_output_bias_is_added_once():
    config = make_model_config(raw_config())
    bias = torch.randn(config.hidden_size)
    shards = [config.shard_weight("model.layers.0.mamba.out_proj.bias", bias, rank, 2)
              for rank in range(2)]
    torch.testing.assert_close(sum(shards), bias)


@pytest.mark.parametrize("tp_size", [1, 2])
def test_row_parallel_can_return_local_projection(monkeypatch, tp_size):
    with tp_override(DistributedInfo(0, tp_size)):
        projection = LinearRowParallel(4, 2, has_bias=True)
    projection.weight.fill_(1)
    projection.bias.fill_(2)
    x = torch.ones(3, 4 // tp_size)
    local = torch.full((3, 2), 4. / tp_size + 2.)
    monkeypatch.setattr(DistributedCommunicator, "all_reduce", classmethod(lambda cls, y: y + 3))
    torch.testing.assert_close(projection.forward(x, reduce_results=False), local)
    torch.testing.assert_close(projection.forward(x), local + (3 if tp_size == 2 else 0))


@pytest.mark.parametrize("replay", [False, True])
def test_mamba2_decode_tiles_for_sharded_falcon(replay):
    from logssms.kernel.linear_attention.tuning import decode_config, mamba2_decode_config

    for heads in (24, 48, 96):
        for batch in (1, 8, 32):
            bk, bv, warps, _ = mamba2_decode_config(batch, heads, 256, 64, replay=replay)
            assert 256 % bk == 64 % bv == 0
            assert 16 <= bv <= 64 and warps in (1, 2, 4)
            assert mamba2_decode_config(batch, heads, 128, 128, replay=replay) == decode_config(batch)
