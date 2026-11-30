from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from logssms.cache.factory import make_linear_cache_spec

if TYPE_CHECKING:
    from logssms.models import ModelConfig


class LinearStatePool:
    def __init__(
        self,
        num_slots        : int,
        num_linear_layers: int,
        conv_dim         : int,
        kernel_size      : int,
        num_v_heads      : int,
        head_k_dim       : int,
        head_v_dim       : int,
        device           : torch.device,
        dtype            : torch.dtype,
        state_dtype      : torch.dtype | None = None,
    ) -> None:
        resolved_state_dtype = dtype if state_dtype is None else state_dtype
        self.conv_state = torch.zeros(
            num_slots, num_linear_layers, conv_dim, kernel_size - 1,
            device=device, dtype=dtype,
        )
        self.recurrent_state = torch.zeros(
            num_slots, num_linear_layers, num_v_heads, head_k_dim, head_v_dim,
            device=device, dtype=resolved_state_dtype,
        )
        self._device = device
        self._dtype = dtype
        self._state_dtype = resolved_state_dtype

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def state_dtype(self) -> torch.dtype:
        return self._state_dtype

def make_linear_state_pool(
    model_config: ModelConfig,
    num_slots   : int,
    device      : torch.device,
    dtype       : torch.dtype,
    state_dtype : torch.dtype | None = None,
) -> LinearStatePool:
    spec = make_linear_cache_spec(model_config)
    num_heads, rows, columns = spec.state_shape
    conv_dim, state_len = spec.conv_shape
    return LinearStatePool(
        num_slots=num_slots,
        num_linear_layers=spec.num_layers,
        conv_dim=conv_dim,
        kernel_size=state_len + 1,
        num_v_heads=num_heads,
        head_k_dim=rows,
        head_v_dim=columns,
        device=device,
        dtype=dtype,
        state_dtype=state_dtype,
    )
