from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


def test_health_reflects_runtime_config(monkeypatch):
    monkeypatch.setattr(
        main,
        "load_stchatgpt_runtime_config",
        lambda: {"api_key": "runtime-secret"},
    )
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "supported_providers" in body
    assert body["stchatgpt_runtime_configured"] is True


def test_stchatgpt_config_get_masks_key_and_post(monkeypatch):
    config = {
        "api_key": "super-secret-key",
        "base_url": "https://bridge.test",
        "client_app_name": "client",
        "persona": "persona",
        "remote_user": "user",
        "reasoning_effort": "high",
    }
    monkeypatch.setattr(main, "load_stchatgpt_runtime_config", lambda: config)
    response = client.get("/stchatgpt-config")
    assert response.status_code == 200
    assert response.json()["api_key_masked"] == "supe…-key"
    assert "super-secret-key" not in response.text

    saved = dict(config, api_key="another-secret", base_url="https://new///")
    monkeypatch.setattr(main, "save_stchatgpt_runtime_config", lambda _: saved)
    response = client.post("/stchatgpt-config", json={"api_key": "another-secret"})
    assert response.status_code == 200
    assert response.json()["base_url"] == "https://new///"
    assert "another-secret" not in response.text


def test_stchatgpt_config_post_requires_first_api_key(monkeypatch):
    monkeypatch.setattr(
        main,
        "save_stchatgpt_runtime_config",
        lambda _: dict(main.DEFAULT_STCHATGPT_RUNTIME_CONFIG),
    )
    response = client.post("/stchatgpt-config", json={})
    assert response.status_code == 400
    assert "API key is required" in response.json()["detail"]


def test_mcp_tools_success_and_failure(monkeypatch):
    async def catalog():
        return {"live": {"description": "live", "inputSchema": {}}}

    monkeypatch.setattr(main, "build_unified_catalog", catalog)
    response = client.get("/mcp-tools")
    assert response.status_code == 200
    assert response.json()["source"] == "live_mcp"
    assert response.json()["tool_count"] == 1

    async def fail():
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(main, "build_unified_catalog", fail)
    response = client.get("/mcp-tools")
    assert response.status_code == 500
    assert "catalog unavailable" in response.json()["detail"]


def test_mcp_tools_refresh_uses_invalidate_and_catalog(monkeypatch):
    calls = []

    async def invalidate():
        calls.append("invalidate")

    async def catalog():
        calls.append("catalog")
        return {"live": {"description": "live", "inputSchema": {}}}

    monkeypatch.setattr(main, "invalidate_mcp_tools_cache", invalidate)
    monkeypatch.setattr(main, "build_unified_catalog", catalog)
    response = client.post("/mcp-tools/refresh")
    assert response.status_code == 200
    assert calls == ["invalidate", "catalog"]
    assert response.json()["tool_count"] == 1


def test_chat_passes_provider_to_agent(monkeypatch):
    seen = {}

    async def fake_agent(message, provider):
        seen.update(message=message, provider=provider)
        return main.ChatResponse(reply="ok", provider=provider)

    monkeypatch.setattr(main, "get_agent_response", fake_agent)
    response = client.post("/chat", json={"message": "status", "provider": "openai"})
    assert response.status_code == 200
    assert response.json()["reply"] == "ok"
    assert seen == {"message": "status", "provider": "openai"}


def test_apply_fix_groovy_full_script_updates_config_and_triggers(monkeypatch):
    captured = {}
    config_xml = "<flow-definition><definition><script>pipeline { old }</script></definition></flow-definition>"

    async def get_config(job):
        assert job == "demo"
        return config_xml

    async def update_config(job, xml):
        captured.update(job=job, xml=xml)

    async def trigger(job):
        captured["trigger"] = job

    monkeypatch.setattr(main, "get_job_config_xml", get_config)
    monkeypatch.setattr(main, "update_job_config_xml", update_config)
    monkeypatch.setattr(main, "trigger_job_build", trigger)
    response = client.post(
        "/apply-fix",
        json={"job_name": "demo", "script_type": "groovy", "new_script": "```groovy\npipeline { new }\n```"},
    )
    assert response.status_code == 200
    assert captured["trigger"] == "demo"
    assert main.extract_inline_pipeline_script(captured["xml"]) == "pipeline { new }"


def test_apply_fix_groovy_snippet_requires_old_script(monkeypatch):
    config_xml = "<flow-definition><definition><script>pipeline { old }</script></definition></flow-definition>"

    async def get_config(job):
        return config_xml

    monkeypatch.setattr(main, "get_job_config_xml", get_config)
    response = client.post(
        "/apply-fix",
        json={"job_name": "demo", "script_type": "groovy", "new_script": "echo new", "auto_trigger": False},
    )
    assert response.status_code == 400
    assert "old_script is required" in response.json()["detail"]


def test_apply_fix_groovy_snippet_bash_and_failure_paths(monkeypatch):
    captured = {}
    pipeline_xml = "<flow-definition><definition><script>pipeline { old }</script></definition></flow-definition>"
    freestyle_xml = "<project><builders><hudson.tasks.Shell><command>echo old</command></hudson.tasks.Shell></builders></project>"

    async def get_config(job):
        return pipeline_xml if job == "groovy" else freestyle_xml

    async def update_config(job, xml):
        captured[job] = xml

    async def trigger(job):
        captured[f"trigger:{job}"] = True

    monkeypatch.setattr(main, "get_job_config_xml", get_config)
    monkeypatch.setattr(main, "update_job_config_xml", update_config)
    monkeypatch.setattr(main, "trigger_job_build", trigger)
    response = client.post(
        "/apply-fix",
        json={
            "job_name": "groovy",
            "script_type": "groovy",
            "old_script": "old",
            "new_script": "new",
            "auto_trigger": False,
        },
    )
    assert response.status_code == 200
    assert main.extract_inline_pipeline_script(captured["groovy"]) == "pipeline { new }"

    response = client.post(
        "/apply-fix",
        json={"job_name": "bash", "script_type": "bash", "new_script": "```bash\n+echo fixed\n```"},
    )
    assert response.status_code == 200
    assert main.extract_freestyle_shell_script(captured["bash"]) == "echo fixed"
    assert captured["trigger:bash"] is True

    async def fail_config(job):
        raise RuntimeError("Jenkins offline")

    monkeypatch.setattr(main, "get_job_config_xml", fail_config)
    response = client.post(
        "/apply-fix",
        json={"job_name": "bad", "script_type": "bash", "new_script": "echo nope"},
    )
    assert response.status_code == 500
    assert "Jenkins offline" in response.json()["detail"]
