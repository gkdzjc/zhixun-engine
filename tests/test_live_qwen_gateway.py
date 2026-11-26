"""Unit tests for the opt-in real-Qwen local gateway."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from member3.live_gateway import PyTRIOQwenGateway, load_api_key
from zhixun_harness.errors import DecisionError


class _Response:
    status_code = 200

    def json(self):
        return {
            "choices": [{"message": {"content": '{"action":"no_update","params":{},"rationale":"ok"}'}}],
            "usage": {"total_tokens": 12},
        }


class _Client:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.request = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def post(self, url, **kwargs):
        self.request = (url, kwargs)
        return _Response()


def test_api_key_can_come_from_the_local_pytrio_profile(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTRIO_API_KEY", raising=False)
    profile = tmp_path / "config.toml"
    profile.write_text('api_key = "local-key"\n', encoding="utf-8")
    assert load_api_key(profile) == "local-key"


def test_gateway_returns_receipt_and_registers_round_call_id():
    round_object = SimpleNamespace(call_ids=[])
    gateway = PyTRIOQwenGateway(
        round_object,
        "secret",
        client_factory=_Client,
    )
    receipt = gateway.call([{"role": "user", "content": "decide"}], max_tokens=64, temperature=0)
    assert receipt.text.startswith('{"action":"no_update"')
    assert receipt.call_id.startswith("pytrio-qwen-")
    assert round_object.call_ids == [receipt.call_id]


def test_gateway_rejects_missing_key():
    with pytest.raises(DecisionError, match="API key"):
        PyTRIOQwenGateway(SimpleNamespace(call_ids=[]), "")
