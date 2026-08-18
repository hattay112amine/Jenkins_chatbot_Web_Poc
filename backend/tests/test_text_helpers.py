import json

import pytest

import main


def test_truncate_and_error_excerpt():
    assert main.truncate_text("short", 10) == "short"
    long_text = "HEAD" * 10 + "TAIL" * 10
    truncated = main.truncate_text(long_text, 20)
    assert "[truncated]" in truncated
    assert truncated.startswith(long_text[:10])
    assert truncated.endswith(long_text[-10:])

    assert main.extract_error_excerpt("one\ntwo") == "one\ntwo"
    lines = [f"line {i}" for i in range(220)]
    lines[120] = "ERROR: broken"
    excerpt = main.extract_error_excerpt("\n".join(lines), max_lines=20)
    assert "ERROR: broken" in excerpt
    assert "line 100" in excerpt
    assert "line 200" not in excerpt
    no_match_lines = [f"plain {i}" for i in range(220)]
    tail = main.extract_error_excerpt("\n".join(no_match_lines), max_lines=20)
    assert tail.splitlines()[0] == "plain 200"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, True), (False, False), (1, True), (0, False), (" YES ", True), ("off", False), (None, False)],
)
def test_to_bool(value, expected):
    assert main.to_bool(value) is expected


def test_text_formatting_and_user_input_cleanup():
    assert main.looks_like_json_text(' {"a": 1} ')
    assert main.looks_like_json_text("[1]")
    assert not main.looks_like_json_text("plain")
    assert main.pretty_json_value({"a": {"b": [1, 2]}, "empty": []}) == (
        "a:\n  b:\n    1, 2\nempty:\n  (empty list)"
    )
    dirty = "\n".join(
        [
            r"PS C:\work>",
            r"& C:\venv\Scripts\Activate.ps1",
            "cd backend",
            "python main.py",
            "+ actual user request",
        ]
    )
    assert main.sanitize_user_input(dirty) == "actual user request"
    assert main.sanitize_user_input("cd backend\npython main.py") == "cd backend\npython main.py"


def test_job_names_lists_and_confirmations():
    assert main.clean_job_name("`folder/job`") == "folder/job"
    assert main.clean_job_name('"folder/job"') == "folder/job"
    assert main.clean_job_name("the job named folder/job.") == "folder/job"
    assert main.clean_job_name(None) is None
    assert main.clean_job_name("") is None
    assert main._as_list(None) == []
    assert main._as_list("a, b") == ["a", "b"]
    assert main._as_list(("a", "b")) == ["a", "b"]
    assert main.summarize_list(["a", "b", "c"], max_items=2) == "a, b +1 more"
    assert main.summarize_list([]) == "none"
    assert main.contains_explicit_confirmation("Yes, confirm")
    assert main.contains_explicit_confirmation("go ahead")
    assert not main.contains_explicit_confirmation("please explain")


def test_script_and_fix_helpers():
    assert main.looks_like_full_groovy_pipeline("pipeline { stages {} }")
    assert main.looks_like_full_groovy_pipeline("node('linux') {}")
    assert not main.looks_like_full_groovy_pipeline("echo 'hello'")
    assert main.sanitize_script_text("```groovy\r\n+ echo(\\${X})\r\n```") == "echo(${X})"
    valid = {
        "job_name": "demo",
        "script_type": "groovy",
        "old_script": "echo old",
        "new_script": "echo new",
        "explanation": "fix",
    }
    assert main.is_complete_fix_payload(valid)
    for key in ("job_name", "script_type", "old_script", "new_script", "explanation"):
        missing = dict(valid)
        missing[key] = ""
        assert not main.is_complete_fix_payload(missing)
    same = dict(valid, new_script="echo old")
    assert not main.is_complete_fix_payload(same)


def test_build_selectors_and_tool_argument_normalization():
    assert main.normalize_build_number(" 12 ") == 12
    assert main.normalize_build_number("last") == "last"
    assert main.normalize_build_number("") is None
    assert main.coerce_build_selector(None) == "lastBuild"
    assert main.coerce_build_selector("") == "lastBuild"
    assert main.coerce_build_selector("latest") == "lastBuild"
    assert main.coerce_build_selector("12") == "12"
    assert main.coerce_build_selector(12) == "12"
    args = main.normalize_admin_tool_args(
        "deleteBuilds",
        {"jobFullName": "`folder/job`", "jobFullNames": "a, b", "buildNumbers": ["1", 2]},
    )
    assert args == {"jobFullName": "folder/job", "jobFullNames": ["a", "b"], "buildNumbers": [1, 2]}
    assert main.normalize_admin_tool_args("x", None) == {}


def test_render_tool_output_hint():
    health = {
        "Quiet Mode": True,
        "Full Queue Size": 2,
        "Buildable Queue Size": 1,
        "Available executors (any label)": 3,
        "Active administrative monitors": ["disk"],
        "Defined clouds that can provide agents (any label)": [],
    }
    hint = main.render_tool_output_hint("getStatus", json.dumps(health))
    assert "Jenkins health snapshot:" in hint
    assert "- Quiet mode: enabled" in hint
    assert "disk" in hint
    assert main.render_tool_output_hint("other", '{"a":{"b":1}}') == "a:\n  b: 1"
    assert main.render_tool_output_hint("other", "plain output") == "plain output"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, "unknown"), (0, "unknown"), ("garbage", "garbage"), (1000, "1970-01-01 00:00:01 UTC")],
)
def test_format_timestamp(value, expected):
    assert main._format_ts(value) == expected


def test_format_duration_shapes():
    assert main._format_duration(None) == "unknown"
    assert main._format_duration("bad") == "bad"
    assert main._format_duration(1000) == "1s"
    assert main._format_duration(65000) == "1m 5s"
    assert main._format_duration(3_661_000) == "1h 1m"
