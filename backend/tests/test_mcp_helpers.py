import json
from types import SimpleNamespace

import main


def test_build_schema_map_accepts_dicts_and_attribute_objects():
    class Tool:
        name = "objectTool"
        description = "object description"
        input_schema = {"type": "object", "properties": {}}

    tools = [
        {"name": "dictTool", "description": "dict description", "inputSchema": {"type": "object"}},
        Tool(),
        {"description": "missing name"},
    ]
    result = main.build_schema_map_from_tools(tools)
    assert result["dictTool"]["inputSchema"]["type"] == "object"
    assert result["objectTool"]["description"] == "object description"
    assert "missing name" not in result


def test_extract_text_from_mcp_result_priorities_and_shapes():
    assert main.extract_text_from_mcp_result(None) == ""
    assert main.extract_text_from_mcp_result("  text ") == "text"
    assert main.extract_text_from_mcp_result(b" bytes ") == "bytes"
    assert main.extract_text_from_mcp_result({"text": "preferred", "output": "other"}) == "preferred"
    assert json.loads(main.extract_text_from_mcp_result({"data": {"value": 1}})) == {"value": 1}
    fallback = main.extract_text_from_mcp_result({"other": 1})
    assert json.loads(fallback) == {"other": 1}
    assert main.extract_text_from_mcp_result(SimpleNamespace(text="object text")) == "object text"
    result = SimpleNamespace(content=[" one ", {"text": "two"}, {"content": {"n": 3}}])
    extracted = main.extract_text_from_mcp_result(result)
    assert extracted.startswith("one\ntwo\n")
    assert '"n": 3' in extracted


def test_normalize_mcp_tool_args():
    assert main.normalize_mcp_tool_args("x", {"jobFullName": "`folder/job`", "buildNumber": "7"}) == {
        "jobFullName": "folder/job",
        "buildNumber": 7,
    }
    assert main.normalize_mcp_tool_args("x", None) == {}
