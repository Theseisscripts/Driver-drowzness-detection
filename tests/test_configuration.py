import json
import pytest
from src.configuration_manager import AppConfig, load_config


def test_default_config_is_valid(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text('{}', encoding='utf-8')
    config = load_config(path)
    assert config.camera_index == 0
    assert config.ear_threshold == 0.22


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError, match='ear_threshold'):
        AppConfig.from_dict({'ear_threshold': 2.0})


def test_unknown_config_key_rejected():
    with pytest.raises(ValueError, match='Unknown configuration'):
        AppConfig.from_dict({'surprise': True})


def test_malformed_json_has_actionable_error(tmp_path):
    path = tmp_path / 'bad.json'
    path.write_text('{', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid JSON'):
        load_config(path)
