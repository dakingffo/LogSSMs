"""Load the pinned FlashStates cache code without importing the vLLM GPU runtime."""

import ast
import builtins
import hashlib
import importlib.util
import logging
import os
import pickle
import sys
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

REVISION = "3cfd432cd83a54a5e538cad7b090e56c27a870f9"
SOURCE = f"https://raw.githubusercontent.com/FutureMLS-Lab/vllm/{REVISION}/vllm"


def sources(*, download=True):
    root = Path(os.environ.get("FLASHSTATES_SOURCE", Path.home() / ".cache/logssms/flashstates" / REVISION))
    for line in Path(__file__).with_name("sources.sha256").read_text().splitlines():
        digest, name = line.split()
        path = root / name
        if download and not path.exists() and "FLASHSTATES_SOURCE" not in os.environ:
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected FlashStates source: {name}")
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} does not match FlashStates {REVISION}")
        yield "vllm." + name.removesuffix(".py").replace("/", "."), path


class RequestStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    PREEMPTED = auto()
    FINISHED_ABORTED = auto()
    FINISHED_LENGTH_CAPPED = auto()


def hash_tokens(value):
    return hashlib.sha256(pickle.dumps(value, protocol=5)).digest()


def load_cache():
    """Resolve vLLM imports privately. No replacement of installed vllm modules."""

    def cdiv(x, n):
        return -(-x // n)

    def unsupported(*args, **kwargs):
        raise NotImplementedError("Only text-only, single-stage GDN replay is supported")

    managers = {}
    registry = SimpleNamespace(
        get_manager_class=lambda spec, role: managers[type(spec)], get_uniform_type_base_spec=type
    )
    events = "BlockStored KVCacheEvent AllBlocksCleared BlockRemoved RecoveryUnitRemoved RecoveryUnitStored"
    modules = {
        "vllm": SimpleNamespace(envs=SimpleNamespace(VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=False)),
        "vllm.config": SimpleNamespace(VllmConfig=object),
        "vllm.logger": SimpleNamespace(init_logger=logging.getLogger),
        "vllm.multimodal.utils": SimpleNamespace(get_mm_features_in_window=unsupported),
        "vllm.utils.hashing": SimpleNamespace(xxhash=unsupported, xxhash_cbor=unsupported),
        "vllm.utils.math_utils": SimpleNamespace(
            cdiv=cdiv, round_up=lambda x, n: cdiv(x, n) * n, round_down=lambda x, n: x // n * n
        ),
        "vllm.utils.torch_utils": SimpleNamespace(get_dtype_size=lambda dtype: dtype.itemsize),
        "vllm.v1.request": SimpleNamespace(Request=object, RequestStatus=RequestStatus),
        "vllm.v1.utils": SimpleNamespace(tensor_data=unsupported),
        "vllm.v1.kv_cache_layout": SimpleNamespace(_DIM_B="B", _DIM_L="L", KVCacheLayout=object),
        "vllm.v1.kv_cache_spec_registry": SimpleNamespace(KVCacheSpecRegistry=registry),
        "vllm.v1.attention.backends.registry": SimpleNamespace(
            MambaAttentionBackendEnum=SimpleNamespace(MAMBA2="mamba2")
        ),
        "vllm.v1.core.kv_cache_metrics": SimpleNamespace(KVCacheMetricsCollector=object),
        "vllm.v1.metrics.stats": SimpleNamespace(PrefixCacheStats=object),
        "vllm.v1.hisparse.block_pool": SimpleNamespace(SharedEventQueueBlockPool=type("UnusedPool", (), {})),
        "vllm.distributed.kv_events": SimpleNamespace(
            MEDIUM_GPU="GPU", MEDIUM_CPU="CPU", **dict.fromkeys(events.split(), object)
        ),
    }

    def resolve(name, *args, **kwargs):
        if name == "vllm" or name.startswith("vllm."):
            return modules[name]
        return builtins.__import__(name, *args, **kwargs)

    cache = SimpleNamespace()
    for name, path in sources():
        if path.stem == "scheduler":
            # Use exactly the scheduler's Mamba chunk clipping rule.
            tree = ast.parse(path.read_text())
            method = next(
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == "_mamba_block_aligned_split"
            )
            scope = dict(vars(cache.kv_cache_interface), Request=object)
            exec(compile(ast.Module([method], []), str(path), "exec"), scope)
            cache.split = scope[method.name]
            continue
        spec = importlib.util.spec_from_file_location("_flashstates_cpu." + name, path)
        module = importlib.util.module_from_spec(spec)
        module.__builtins__ = dict(vars(builtins), __import__=resolve)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
        setattr(cache, path.stem, module)
    managers.update(
        {
            cache.kv_cache_interface.FullAttentionSpec: cache.single_type_kv_cache_manager.FullAttentionManager,
            cache.kv_cache_interface.MambaSpec: cache.single_type_kv_cache_manager.MambaManager,
        }
    )
    cache.kv_cache_utils.init_none_hash(hash_tokens)
    return cache
