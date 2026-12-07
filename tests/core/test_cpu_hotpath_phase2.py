from dataclasses import fields

import pytest
import torch

from logssms.cache.metadata import CacheMetadata
from logssms.core import Batch, ChunkedRequest, Request, SamplingParams
from logssms.utils.batch import BatchIndices


def _request(table, length, *, finished=False, chunked=False):
    request_type = ChunkedRequest if chunked else Request
    return request_type(
        input_ids=torch.zeros(length, dtype=torch.int32, device="cpu"),
        table_idx=table,
        cached_len=length - 1,
        output_len=1,
        uid=table,
        sampling_params=SamplingParams(),
        cache_handle=None,
        max_device_len=length if finished else length + 1,
    )


def _assert_same_indices(actual, expected):
    def check(got, want, name):
        if isinstance(want, torch.Tensor):
            assert got.device == want.device, name
            assert got.dtype == want.dtype, name
            assert got.shape == want.shape, name
            if want.is_cpu:
                assert got.is_pinned() == want.is_pinned(), name
            assert torch.equal(got, want), name
        elif isinstance(want, tuple):
            for got_item, want_item in zip(got, want, strict=True):
                check(got_item, want_item, name)
        else:
            assert got == want, name

    for field in fields(BatchIndices):
        check(getattr(actual, field.name), getattr(expected, field.name), field.name)


@pytest.mark.parametrize("page_size", [1, 16])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("with_replay", [False, True])
@pytest.mark.parametrize("device_type", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
])
def test_decode_indices_match_general(page_size, padded, with_replay, device_type, monkeypatch):
    device = torch.device(device_type)
    reqs = [
        _request(4, 16),
        _request(1, 9, chunked=True),
        _request(2, 17, finished=True),
        _request(0, 32),
        _request(3, 1),
    ]
    batch = Batch(reqs, "decode")
    batch.padded_reqs = reqs + [_request(5, 1)] * 3 if padded else reqs
    if with_replay:
        batch.cache_metadata = CacheMetadata(replay_counts=[i % 3 for i in range(batch.padded_size)])

    expected, = BatchIndices._make_general(batch, device, page_size)

    def unexpected_general_path(*args, **kwargs):
        pytest.fail("one-token decode should use the specialized path")

    monkeypatch.setattr(BatchIndices, "_make_general", unexpected_general_path)
    actual = BatchIndices.make(batch, device, page_size)
    _assert_same_indices(actual, expected)
    assert actual.write_tuple[1].tolist() == [16, -1, 32, 1]
    assert actual.sample_tuple[0].tolist() == [0, 2, 3, 4]

    # Keep older packets live while later calls reuse the staging storage.
    old_lengths = actual.seq_lens_cpu.detach()
    later_packets = []
    for _ in range(12):
        for req in reqs:
            req.cached_len += 1
            req.device_len += 1
        later_packets.append(BatchIndices.make(batch, device, page_size))
    _assert_same_indices(actual, expected)
    assert torch.equal(old_lengths, expected.seq_lens_cpu)
    for step, packet in enumerate(later_packets, 1):
        assert packet.seq_lens_gpu[0].item() == 16 + step
        assert packet.seq_lens_cpu[0].item() == 16 + step


@pytest.mark.parametrize("cached", [12, 15])
def test_decode_indices_with_empty_sample_tail(cached):
    req = _request(0, 16, chunked=True)
    req.cached_len = cached
    batch = Batch([req], "decode")
    batch.padded_reqs = batch.reqs
    device = torch.device("cpu")
    actual = BatchIndices.make(batch, device, 16)
    expected, = BatchIndices._make_general(batch, device, 16)
    _assert_same_indices(actual, expected)
    assert all(t.numel() == 0 for t in (*actual.sample_tuple, *actual.write_tuple))
