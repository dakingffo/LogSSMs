from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from logssms.cache.logstate.layout import LOG_STATE_GRANULARITY

LOG_STATE_GRANULARITIES = (16, 32, 64)


class BaseCacheConfig:
    @property
    def prefill_alignment(self) -> int:
        return 64

    @property
    def page_size(self) -> int:
        raise NotImplementedError


@dataclass(frozen=True)
class NaiveCacheConfig(BaseCacheConfig):
    page_size: int = 256

    def __post_init__(self) -> None:
        if self.page_size <= 0:
            raise ValueError("Cache page size must be positive.")


@dataclass(frozen=True)
class RadixCacheConfig(BaseCacheConfig):
    page_size: int = 256

    def __post_init__(self) -> None:
        if self.page_size <= 0:
            raise ValueError("Cache page size must be positive.")


@dataclass(frozen=True)
class MarconiCacheConfig(BaseCacheConfig):
    block_size: int = 128
    bootstrap_multiplier: int = 5

    def __post_init__(self):
        if self.block_size < 0 or self.block_size % 64:
            raise ValueError("Marconi block size must be zero (auto) or a multiple of 64")
        if self.bootstrap_multiplier < 1:
            raise ValueError("Marconi bootstrap multiplier must be positive")

    @property
    def page_size(self) -> int:
        return self.block_size


@dataclass(frozen=True)
class LogStateCacheConfig(BaseCacheConfig):
    granularity              : int  = LOG_STATE_GRANULARITY
    enable_eager_state       : bool = False
    enable_merge_adjustment  : bool = True
    min_sampling_len         : int  = 8192
    max_density_exponent     : float = 16.0
    hit_half_life            : int = 1024
    enable_hit_materialization: bool = True
    enable_exponent_fitting  : bool = True
    prior_exposure           : float = 32.0
    prior_tail_alpha         : float = 0.944

    def __post_init__(self) -> None:
        if self.granularity not in LOG_STATE_GRANULARITIES:
            raise ValueError(
                "LogState granularity must be one of "
                f"{LOG_STATE_GRANULARITIES}, got {self.granularity}."
            )
        if self.min_sampling_len <= 0:
            raise ValueError("Minimum sampling length must be positive.")
        if self.max_density_exponent <= 0 or self.hit_half_life <= 0:
            raise ValueError("Density exponent limit and hit half-life must be positive.")
        if not isfinite(self.prior_exposure) or self.prior_exposure <= 0:
            raise ValueError("Prior exposure must be finite and positive.")
        if not 0 < self.prior_tail_alpha < 1:
            raise ValueError("Prior tail alpha must be between 0 and 1.")

    @property
    def prefill_alignment(self) -> int:
        return self.granularity

    @property
    def page_size(self) -> int:
        return self.granularity


__all__ = [
    "BaseCacheConfig",
    "LOG_STATE_GRANULARITIES",
    "LogStateCacheConfig",
    "NaiveCacheConfig",
    "RadixCacheConfig",
    "MarconiCacheConfig",
]
