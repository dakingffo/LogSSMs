import msgpack
import torch

from logssms.core import Request, SamplingParams
from logssms.kernel.metadata import write_cache_mapping
from logssms.message import BatchBackendMsg, DetokenizeMsg
from logssms.message.queue import _encode_message
from logssms.message.utils import deserialize_type, serialize_type


def test_request_append_host_token_growth_and_view():
    init = torch.tensor([10, 11, 12], dtype=torch.int32)
    req = Request(
        input_ids=init,
        table_idx=0,
        cached_len=0,
        output_len=200,
        uid=1,
        sampling_params=SamplingParams(max_tokens=200, ignore_eos=True),
        cache_handle=None,
        max_device_len=256,
    )
    for tok in range(13, 150):
        req.append_host_token(tok)
    assert req.input_ids.dtype == torch.int32
    assert req.input_ids.tolist() == list(range(10, 150))
    assert req.confirmed_decode_prefix_len == 0

    req.append_host(torch.tensor([150, 151], dtype=torch.int32))
    assert req.input_ids.tolist() == list(range(10, 152))

    # Reassignment via property setter must reset buffer cleanly.
    req.input_ids = torch.tensor([1, 2], dtype=torch.int32)
    req.append_host_token(3)
    assert req.input_ids.tolist() == [1, 2, 3]


def test_fast_detokenize_batch_wire_roundtrip():
    msgs = [
        DetokenizeMsg(uid=1, next_token=42, finished=False, return_token_ids=True, cached_tokens=None),
        DetokenizeMsg(uid=2, next_token=99, finished=True, return_token_ids=False, cached_tokens=128),
    ]
    batch = BatchBackendMsg(data=msgs)
    raw = _encode_message(batch, serialize_type)
    cls_map = {"BatchBackendMsg": BatchBackendMsg, "DetokenizeMsg": DetokenizeMsg}
    decoded = deserialize_type(cls_map, msgpack.unpackb(raw, raw=False))
    assert isinstance(decoded, BatchBackendMsg)
    assert len(decoded.data) == 2
    for orig, got in zip(msgs, decoded.data, strict=True):
        assert type(got) is DetokenizeMsg
        assert vars(got) == vars(orig)


def test_write_cache_mapping_tensor_and_list_equivalence():
    regions_list = [(0, 16, 32, 100, 5), (2, 0, 16, 200, 7)]
    regions_tensor = torch.tensor(regions_list, dtype=torch.int32)

    pt_a = torch.full((4, 64), -1, dtype=torch.int32)
    st_a = torch.full((4, 64), -1, dtype=torch.int32)
    write_cache_mapping(regions_list, pt_a, st_a, page_size=16)

    pt_b = torch.full((4, 64), -1, dtype=torch.int32)
    st_b = torch.full((4, 64), -1, dtype=torch.int32)
    write_cache_mapping(regions_tensor, pt_b, st_b, page_size=16)

    assert torch.equal(pt_a, pt_b)
    assert torch.equal(st_a, st_b)
