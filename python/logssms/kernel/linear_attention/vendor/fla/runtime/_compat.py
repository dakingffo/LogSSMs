# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import inspect

import torch
import triton

from ._config import FLA_CACHE_RESULTS

SUPPORTS_AUTOTUNE_CACHE = "cache_results" in inspect.signature(triton.autotune).parameters
autotune_cache_kwargs = {"cache_results": FLA_CACHE_RESULTS} if SUPPORTS_AUTOTUNE_CACHE else {}

if not torch.cuda.is_available():
    def _benchmark_on_launch(*args, **kwargs):
        return triton.runtime.driver.active.get_benchmarker()(*args, **kwargs)

    autotune_cache_kwargs["do_bench"] = _benchmark_on_launch
