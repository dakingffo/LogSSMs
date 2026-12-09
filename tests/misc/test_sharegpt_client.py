import json
import sys
from types import SimpleNamespace

from experiment.multiturn.sharegpt import client


def test_sharegpt_warmup_precedes_measurement_and_has_separate_history(monkeypatch, tmp_path):
    tokenizer = SimpleNamespace(chat_template="test-template")
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: tokenizer),
    ))
    monkeypatch.setattr(client, "ChatProtocol", lambda tok: SimpleNamespace(tokenizer=tok, kwargs={}))

    def select_sessions(*args, num_sessions, **kwargs):
        assert num_sessions == 6
        turn = client.Turn((1,), None)
        return [client.Session(str(i), (turn, turn)) for i in range(num_sessions)]

    calls = []

    async def replay(base, model, sessions, *, output_len, history, ignore_eos, **kwargs):
        assert not ignore_eos
        ids = [session.uid for session in sessions]
        calls.append((ids, output_len))
        history.extend({"session_id": uid} for uid in ids)
        return {"sessions": len(sessions), "cache": None, "exact_continuations": 0,
                "ttft_ms": [0] * 5, "output_tok_per_s": 0}

    monkeypatch.setattr(client, "select_sessions", select_sessions)
    monkeypatch.setattr(client, "run_point", replay)
    assert client.main([
        "--api", "logssms", "--base-url", "http://localhost", "--tokenizer", "test",
        "--num-sessions", "2", "--out-dir", str(tmp_path), "--name", "run",
    ]) == 0

    assert calls == [(["2", "3", "4", "5"], 64), (["0", "1"], 1024)]
    run = tmp_path / "run"
    manifest = json.loads((run / "manifest.json").read_text())
    assert [session["uid"] for session in manifest["sessions"]] == ["0", "1"]
    assert [session["uid"] for session in manifest["warmup_sessions"]] == ["2", "3", "4", "5"]
    assert manifest["warmup_output_len"] == 64
    history = json.loads((run / "history.json").read_text())
    assert [row["session_id"] for row in history["requests"]] == ["0", "1"]
    assert [row["session_id"] for row in history["warmup_requests"]] == ["2", "3", "4", "5"]
    report = json.loads((run / "report.json").read_text())
    assert report["stats"]["sessions"] == 2
    assert report["warmup"]["sessions"] == 4
