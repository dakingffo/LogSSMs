from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from transformers import PretrainedConfig

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class LinearCacheSpec:

    recurrent_type: str
    num_layers    : int
    state_shape   : tuple[int, int, int]
    conv_shape    : tuple[int, int]

    def slot_bytes(self, itemsize: int, state_itemsize: int | None = None) -> int:
        heads, rows, columns = self.state_shape
        channels, history = self.conv_shape
        state_bytes = itemsize if state_itemsize is None else state_itemsize
        return self.num_layers * (heads * rows * columns * state_bytes + channels * history * itemsize)


@dataclass(frozen=True)
class AffineLogCacheSpec(LinearCacheSpec):

    num_groups: int


@dataclass(frozen=True)
class RotaryConfig:
    rotary_dim  : int
    max_position: int
    base        : float
    scaling     : dict[str, Any] | None


@dataclass(frozen=True)
class ModelConfig:
    num_layers         : int
    num_qo_heads       : int
    num_kv_heads       : int
    head_dim           : int
    hidden_size        : int
    vocab_size         : int
    rms_norm_eps       : float
    rotary_config      : RotaryConfig
    tie_word_embeddings: bool
    architectures      : list[str]
    default_state_dtype: str | None = field(default=None, kw_only=True)

    @property
    def is_moe(self) -> bool:
        return False

    @property
    def is_hybrid(self) -> bool:
        return False

    @property
    def num_attention_layers(self) -> int:
        return self.num_layers

    @property
    def num_linear_layers(self) -> int:
        return 0

    def make_linear_cache_spec(self, tp_size: int) -> LinearCacheSpec | None:
        return None

    def resolved_state_dtype(self, model_dtype: torch.dtype) -> torch.dtype:
        if self.default_state_dtype is None:
            return model_dtype
        import torch
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return dtype_map[self.default_state_dtype]

    def shard_weight(
        self, name: str, tensor: torch.Tensor, rank: int, tp_size: int,
    ) -> torch.Tensor | None:
        return None


def unwrap_text_config(
    config: PretrainedConfig,
) -> tuple[PretrainedConfig, PretrainedConfig]:
    text = getattr(config, "text_config", None)
    return config, text if text is not None else config


def make_common_config_kwargs(
    top : PretrainedConfig,
    text: PretrainedConfig,
) -> dict[str, Any]:
    num_qo_heads = text.num_attention_heads
    head_dim = getattr(text, "head_dim", None) or text.hidden_size // num_qo_heads
    rope_scaling = getattr(text, "rope_scaling", None) or getattr(top, "rope_scaling", None)
    rope_params = getattr(text, "rope_parameters", None) or {}
    rope_theta = (
        getattr(text, "rope_theta", None)
        or getattr(top, "rope_theta", None)
        or rope_params.get("rope_theta")
        or (rope_scaling.get("rope_theta") if rope_scaling else None)
    )
    partial_rotary_factor = float(
        rope_params.get(
            "partial_rotary_factor", getattr(text, "partial_rotary_factor", 1.0)
        )
    )
    architectures = (
        getattr(top, "architectures", None)
        or getattr(text, "architectures", None)
        or ["LlamaForCausalLM"]
    )

    return {
        "num_layers"          : text.num_hidden_layers,
        "num_qo_heads"        : num_qo_heads,
        "num_kv_heads"        : getattr(text, "num_key_value_heads", num_qo_heads),
        "head_dim"            : head_dim,
        "hidden_size"         : text.hidden_size,
        "vocab_size"          : text.vocab_size,
        "rms_norm_eps"        : text.rms_norm_eps,
        "rotary_config"       : RotaryConfig(
            rotary_dim=int(head_dim * partial_rotary_factor),
            max_position=text.max_position_embeddings,
            base=rope_theta,
            scaling=rope_scaling,
        ),
        "tie_word_embeddings" : getattr(text, "tie_word_embeddings", False),
        "architectures"       : list(architectures),
        "default_state_dtype" : (
            getattr(text, "mamba_ssm_dtype", None)
            or getattr(top, "mamba_ssm_dtype", None)
        ),
    }


def make_moe_config_kwargs(config: PretrainedConfig) -> dict[str, Any]:
    return {
        "num_experts"          : getattr(
            config, "num_local_experts", getattr(config, "num_experts", 0)
        ),
        "num_experts_per_tok"  : config.num_experts_per_tok,
        "moe_intermediate_size": config.moe_intermediate_size,
        "norm_topk_prob"       : getattr(config, "norm_topk_prob", False),
    }


__all__ = ["ModelConfig", "RotaryConfig", "LinearCacheSpec", "AffineLogCacheSpec", "unwrap_text_config", "make_common_config_kwargs", "make_moe_config_kwargs"]
