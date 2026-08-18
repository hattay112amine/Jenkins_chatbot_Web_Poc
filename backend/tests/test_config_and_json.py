import hashlib
import json

import pytest

import main


def test_config_helpers_and_provider_resolution(monkeypatch, tmp_path):
    runtime_file = tmp_path / "runtime.json"
    monkeypatch.setattr(main, "RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(main, "STCHATGPT_RUNTIME_FILE", runtime_file)

    defaults = main.load_stchatgpt_runtime_config()
    assert defaults["api_key"] == ""
    assert defaults["base_url"] == main.STCHATGPT_BASE_URL.rstrip("/")

    saved = main.save_stchatgpt_runtime_config(
        {"api_key": "secret-key", "base_url": "https://example.test///", "reasoning_effort": " HIGH "}
    )
    assert saved["api_key"] == "secret-key"
    assert saved["base_url"] == "https://example.test"
    assert saved["reasoning_effort"] == "high"
    merged = main.save_stchatgpt_runtime_config({"persona": "new-persona"})
    assert merged["api_key"] == "secret-key"
    assert json.loads(runtime_file.read_text())["persona"] == "new-persona"

    assert main._normalize_string(None, "fallback") == "fallback"
    assert main._normalize_string("  value ") == "value"
    assert main._mask_api_key("") == ""
    assert main._mask_api_key("short") == "********"
    assert main._mask_api_key("abcdefghijk") == "abcd…hijk"
    assert main.resolve_provider(" OPENAI ") == "openai"
    assert main.resolve_provider(None) == "ollama"
    assert main.resolve_provider("unknown") == "ollama"

    expected = hashlib.sha1(b"app_service_key_42_nonce").hexdigest()
    assert main.build_stchatgpt_auth_token("app", "service", "key", 42, "nonce") == expected


def test_runtime_load_ignores_empty_stored_values(monkeypatch, tmp_path):
    runtime_file = tmp_path / "runtime.json"
    runtime_file.write_text(json.dumps({"api_key": "", "base_url": " https://stored/ ", "persona": None}))
    monkeypatch.setattr(main, "RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(main, "STCHATGPT_RUNTIME_FILE", runtime_file)
    loaded = main.load_stchatgpt_runtime_config()
    assert loaded["api_key"] == ""
    assert loaded["base_url"] == "https://stored"


def test_json_fence_extraction_and_repairs():
    assert main.strip_markdown_fences("```json\n{}\n```") == "{}"
    source = '{"outer": {"text": "brace } and \\"quote\\""}, "ok": true}'
    assert main.extract_first_json_object("prose " + source + " trailing") == source
    assert main.extract_first_json_object("no object here") is None
    assert main.repair_model_json_text(r"\${BUILD_NUMBER} “ok” ‘yes’") == '${BUILD_NUMBER} "ok" \'yes\''

    raw = '{"message": "line one\nline two\tend"}'
    assert json.loads(main.escape_raw_control_chars_in_strings(raw))["message"] == "line one\nline two\tend"
    escaped = main.escape_invalid_json_escapes(r'{"ok":"\n\u0041\q"}')
    assert json.loads(escaped)["ok"] == "\nA\\q"


def test_parse_model_json_repairs_realistic_model_output():
    result = main.parse_model_json(
        'Here is the answer:\n```json\n'
        '{“script”: “echo(\\${BUILD_NUMBER})\nnext”, “ok”: true}\n'
        '```'
    )
    assert result == {"script": "echo(${BUILD_NUMBER})\nnext", "ok": True}


def test_parse_model_json_empty_input_raises():
    with pytest.raises(ValueError, match="Empty model response"):
        main.parse_model_json("")
