from __future__ import annotations

from typing import Any, Type

import numpy as np
import torch


_DETOKENIZE_FIELDS = frozenset(("uid", "next_token", "finished", "return_token_ids", "cached_tokens"))


def _serialize_any(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _serialize_any(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        return type(value)(_serialize_any(v) for v in value)
    elif isinstance(value, (int, float, str, type(None), bool, bytes)):
        return value
    else:
        return serialize_type(value)


def _serialize_object(obj: Any) -> dict:
    serialized = {"__type__": obj.__class__.__name__}
    for key, value in vars(obj).items():
        serialized[key] = _serialize_any(value)
    return serialized


def _serialize_detokenize(msg: Any) -> dict:
    attrs = vars(msg)
    if (
        attrs.keys() != _DETOKENIZE_FIELDS
        or type(attrs["uid"]) is not int
        or type(attrs["finished"]) is not bool
        or type(attrs["return_token_ids"]) is not bool
        or (attrs["cached_tokens"] is not None and type(attrs["cached_tokens"]) is not int)
    ):
        return _serialize_object(msg)

    token = attrs["next_token"]
    if type(token) is int:
        return {"__type__": "DetokenizeMsg", **attrs}
    return {"__type__": "DetokenizeMsg", **attrs, "next_token": _serialize_any(token)}


def serialize_type(self) -> dict:
    cls = type(self)
    name = cls.__name__
    if name == "DetokenizeMsg":
        from .tokenizer import DetokenizeMsg

        if cls is DetokenizeMsg:
            return _serialize_detokenize(self)
    elif name in ("BatchBackendMsg", "BatchTokenizerMsg"):
        from .backend import BatchBackendMsg
        from .tokenizer import BatchTokenizerMsg, DetokenizeMsg

        attrs = vars(self)
        if (
            (cls is BatchBackendMsg or cls is BatchTokenizerMsg)
            and len(attrs) == 1
            and type(data := attrs.get("data")) is list
        ):
            return {
                "__type__": name,
                "data": [
                    _serialize_detokenize(msg) if type(msg) is DetokenizeMsg else _serialize_any(msg)
                    for msg in data
                ],
            }
    if isinstance(self, torch.Tensor):
        assert self.dim() == 1, "we can only serialize 1D tensor for now"
        return {"__type__": "Tensor", "buffer": self.numpy().tobytes(), "dtype": str(self.dtype)}
    return _serialize_object(self)


def _deserialize_any(cls_map: dict[str, Type], data: Any) -> Any:
    if isinstance(data, dict):
        if "__type__" in data:
            return deserialize_type(cls_map, data)
        else:
            return {k: _deserialize_any(cls_map, v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(_deserialize_any(cls_map, d) for d in data)
    elif isinstance(data, (int, float, str, type(None), bool, bytes)):
        return data
    else:
        raise ValueError(f"Cannot deserialize type {type(data)}")


def deserialize_type(cls_map: dict[str, Type], data: dict) -> Any:
    type_name = data["__type__"]

    if type_name == "Tensor":
        buffer = data["buffer"]
        dtype_str = data["dtype"].replace("torch.", "")
        np_dtype = getattr(np, dtype_str)
        assert isinstance(buffer, bytes)
        np_tensor = np.frombuffer(buffer, dtype=np_dtype)
        return torch.from_numpy(np_tensor.copy())

    cls = cls_map[type_name]
    kwargs = {}
    for k, v in data.items():
        if k == "__type__":
            continue
        kwargs[k] = _deserialize_any(cls_map, v)
    return cls(**kwargs)
