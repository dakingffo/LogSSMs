from __future__ import annotations

from dataclasses import dataclass
from math import gcd

from logssms.utils import div_ceil

import torch

LOG_STATE_GRANULARITY = 16
LOG_STATE_REPLAY_WINDOW = 16


@dataclass(frozen=True)
class LogStateSlotLayout:
    page_size        : int
    num_linear_layers: int
    num_key_heads    : int
    num_value_heads  : int
    head_k_dim       : int
    head_v_dim       : int
    conv_dim         : int
    state_len        : int
    dtype            : torch.dtype
    granularity      : int = LOG_STATE_GRANULARITY
    state_dtype      : torch.dtype | None = None

    def __post_init__(self) -> None:
        if self.state_dtype is None:
            object.__setattr__(self, "state_dtype", self.dtype)
        assert self.dtype in (torch.bfloat16, torch.float16, torch.float32), (
            f"LogState payload dtype must be bfloat16, float16, or float32, got {self.dtype}."
        )
        assert self.state_dtype in (torch.bfloat16, torch.float16, torch.float32), (
            f"LogState state_dtype must be bfloat16, float16, or float32, got {self.state_dtype}."
        )
        assert self.page_size > 0
        assert self.granularity > 0
        assert self.page_size % self.granularity == 0, (
            f"LogState page size {self.page_size} must be divisible by "
            f"the {self.granularity}-token storage granularity."
        )
        assert self.num_linear_layers > 0
        assert self.num_key_heads > 0
        assert self.num_value_heads > 0
        assert self.num_value_heads % self.num_key_heads == 0, (
            "LogState requires an integer number of value heads per key head."
        )
        assert self.head_k_dim > 0
        assert self.head_v_dim > 0
        assert self.conv_dim > 0
        assert self.state_len > 0

    @property
    def num_granules(self) -> int:
        return self.page_size // self.granularity

    @property
    def head_log_key_bytes(self) -> int:
        return self.page_size * self.head_k_dim * self.dtype.itemsize

    @property
    def head_log_value_bytes(self) -> int:
        return self.page_size * self.head_v_dim * self.dtype.itemsize

    @property
    def head_recurrent_state_bytes(self) -> int:
        assert self.state_dtype is not None
        return self.head_k_dim * self.head_v_dim * self.state_dtype.itemsize

    @property
    def log_payload_bytes(self) -> int:
        return self.num_linear_layers * self.page_size * (
            self.num_key_heads * self.head_k_dim + self.num_value_heads * self.head_v_dim
        ) * self.dtype.itemsize

    def head_payload_bytes(self, frame_bytes: int) -> int:
        size = self.head_recurrent_state_bytes
        if frame_bytes % size == 0:
            return size
        padded = 1 << (size - 1).bit_length()
        if frame_bytes % padded != 0 and padded % frame_bytes != 0:
            raise ValueError("Linear head payload cannot be aligned within a KV frame")
        return padded

    def select_frame_bytes(self, kv_page_bytes: int, recurrent_type: str) -> int:
        try:
            head_bytes = self.head_payload_bytes(kv_page_bytes)
        except ValueError:
            pass
        else:
            if self.log_decay_bytes <= kv_page_bytes and (
                recurrent_type != "gdn" or kv_page_bytes % head_bytes == 0
            ):
                return kv_page_bytes
        return gcd(kv_page_bytes, self.log_payload_bytes, self.head_recurrent_state_bytes)

    @property
    def log_decay_bytes(self) -> int:
        return (
            self.num_linear_layers * self.page_size * self.num_value_heads
            * torch.float32.itemsize
        )

    @property
    def conv_state_bytes(self) -> int:
        return (
            self.num_linear_layers * self.num_granules * self.conv_dim
            * self.state_len * self.dtype.itemsize
        )

    def frame_capacity(self, available_bytes: int, kv_page_bytes: int, frame_bytes: int) -> int:
        frames = available_bytes // frame_bytes
        if frame_bytes == kv_page_bytes and self.log_decay_bytes <= frame_bytes:
            return frames
        kv_frames = kv_page_bytes // frame_bytes
        state_frames = div_ceil(
            self.num_linear_layers * self.num_value_heads * self.head_payload_bytes(frame_bytes), frame_bytes,
        )
        log_frames = div_ceil(self.log_payload_bytes, frame_bytes)
        conv_frames = div_ceil(self.conv_state_bytes // self.num_granules, frame_bytes)
        decay_frames = self.log_decay_bytes // frame_bytes
        if self.log_decay_bytes == frame_bytes:
            decay_frames = 0  # The one-record bitmap still owns this frame.
        min_slot_frames = min(state_frames + conv_frames,
                              log_frames + self.num_granules * conv_frames + decay_frames)
        descriptor_bytes = 4 * (max(state_frames, log_frames) + self.num_granules * conv_frames + decay_frames + 2)

        low, high = 0, frames
        while low < high:
            mid = (low + high + 1) // 2
            kv_descriptor_bytes = mid // kv_frames * kv_frames * 4 if kv_frames > 1 else 0
            used = mid * frame_bytes + mid // min_slot_frames * descriptor_bytes + kv_descriptor_bytes
            if used <= available_bytes:
                low = mid
            else:
                high = mid - 1
        return low
