import main


def test_action_meta_representative_tools():
    delete = main.build_action_meta("deleteJob", {"jobFullName": "`folder/job`"})
    assert delete.type == "delete_job"
    assert delete.severity == "danger"
    assert delete.target == "Job: folder/job"

    trigger = main.build_action_meta("triggerJobBuild", {"jobFullName": "demo"})
    assert trigger.type == "trigger_build"
    assert trigger.severity == "success"

    many = main.build_action_meta("triggerJobsBuilds", {"jobFullNames": "a,b,c"})
    assert many.targets == ["a", "b", "c"]
    assert "a, b, c" in many.target

    build = main.build_action_meta("deleteBuild", {"jobFullName": "demo", "buildNumber": "12"})
    assert build.build_numbers == [12]
    assert "Build 12" in build.target
    latest = main.build_action_meta("abortBuild", {"jobFullName": "demo", "buildNumber": "latest"})
    assert latest.build_numbers is None

    batches = main.build_action_meta("deleteBuilds", {"jobFullName": "demo", "buildNumbers": ["1", 2]})
    assert batches.targets == ["demo#1", "demo#2"]
    assert batches.build_numbers == [1, 2]
    unknown = main.build_action_meta("other", {})
    assert (unknown.type, unknown.severity) == ("admin_action", "info")


def test_mcp_action_meta_and_confirmation_reply():
    mapped = main.build_mcp_tool_action_meta("triggerBuild", {"jobFullName": "demo"})
    assert mapped.type == "trigger_build"
    assert main.build_mcp_tool_action_meta("unmapped", {}) is None

    for tool, args in [
        ("deleteJob", {"jobFullName": "demo"}),
        ("deleteBuild", {"jobFullName": "demo", "buildNumber": 3}),
        ("abortBuilds", {"jobFullName": "demo", "buildNumbers": [1, 2]}),
    ]:
        reply, action = main.build_confirmation_reply(tool, args)
        assert action.requires_confirmation is True
        assert action.status == "confirmation_required"
        assert action.confirmation_text in reply
        assert main.contains_explicit_confirmation(action.confirmation_text)
        assert "confirm" in reply.lower()


def test_catalog_rendering_and_response_grouping(monkeypatch):
    schema = {
        "tool": {
            "description": "x" * 300,
            "inputSchema": {
                "properties": {
                    "required": {"type": ["string", "null"], "description": "needed"},
                    "optional": {"type": "integer", "description": "optional"},
                },
                "required": ["required"],
            },
        },
        "empty": {"description": "none", "inputSchema": {}},
    }
    rendered = main.render_catalog_for_llm(schema)
    assert "required (string|null) [req]" in rendered
    assert "optional (integer) [opt]" in rendered
    assert "..." in rendered
    assert "(no parameters)" in rendered

    monkeypatch.setattr(main, "TOOLS_CATALOG_MAX_ITEMS_PER_GROUP", 1)
    response = main.build_tools_catalog_response(
        {
            "mcp": {"description": "mcp", "inputSchema": {}},
            "deleteJob": main.INTERNAL_TOOL_SCHEMAS["deleteJob"],
            "second": {"description": "second", "inputSchema": {}},
        }
    )
    assert response.source == "live_mcp"
    assert response.tool_count == 3
    groups = {group.title: group for group in response.groups}
    assert len(groups["MCP server tools"].tools) == 1
    assert len(groups["Internal tools"].tools) == 1
    assert groups["Internal tools"].tools[0].internal


def test_fix_and_catalog_intent_detection():
    assert main._is_fix_request("Please repair the broken pipeline")
    assert main._is_fix_request("propose_fix")
    assert not main._is_fix_request("show the latest build")
    assert main._is_catalog_query("What tools are available?")
    assert main._is_catalog_query("list MCP tools")
    assert not main._is_catalog_query("delete the job")


def test_contains_console_log_markers():
    assert main.contains_console_log_markers("ERROR: failure")
    assert main.contains_console_log_markers("build log\nFinished: FAILURE")
    assert main.contains_console_log_markers("org.codehaus.groovy.control.MultipleCompilationErrorsException")
    assert main.contains_console_log_markers("stack:\n    at Foo.bar(Foo.java:1)")
    assert not main.contains_console_log_markers("")
    assert not main.contains_console_log_markers("please trigger the demo job")
