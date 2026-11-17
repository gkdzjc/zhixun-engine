import json

import pytest

from zhixun_harness.config import HarnessConfig, load_config
from zhixun_harness.errors import ConfigError


def test_defaults_are_valid():
    config = HarnessConfig()
    assert config.gate["direction"] == "maximize"
    assert config.pipeline == "fakes"


def test_unknown_config_field_is_rejected(tmp_path):
    path = tmp_path / "harness.json"
    path.write_text(json.dumps({"schema_version": "harness-config.v1", "unknown": 1}))
    with pytest.raises(ConfigError):
        load_config(path)


def test_invalid_gate_direction_is_rejected():
    with pytest.raises(ConfigError):
        HarnessConfig(gate={"direction": "sideways"})
