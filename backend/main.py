import os
import re
import json
import asyncio
import hashlib
import time
import uuid
import traceback
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal, Optional, Tuple, List, Dict, Any
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from mcp import ClientSession
from mcp.client.sse import sse_client

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# ERRORS
# ============================================================

class ConfigurationError(RuntimeError):
    """A required runtime configuration (env var, API key) is missing or invalid."""


class UpstreamServiceError(RuntimeError):
    """Jenkins, the MCP server or the LLM backend failed or returned unusable data."""


def describe_http_error(error: httpx.HTTPStatusError, *, max_body_chars: int = 500) -> str:
    body = (error.response.text or "").strip().replace("\n", " ")
    if len(body) > max_body_chars:
        body = body[:max_body_chars] + "..."
    detail = f"HTTP {error.response.status_code} from {error.request.url}"
    return f"{detail}: {body}" if body else detail


# ============================================================
# CONFIG
# ============================================================

JENKINS_BASE_URL   = os.getenv("JENKINS_URL", "http://localhost:8080").rstrip("/")
JENKINS_MCP_URL    = os.getenv("JENKINS_MCP_URL", "http://localhost:8080/mcp-server/sse")

MODEL_NAME    = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/chat")

STCHATGPT_BASE_URL         = os.getenv("STCHATGPT_BASE_URL", "https://api-ai-bridge.st.com/chatgpt/api/client-apps").rstrip("/")
STCHATGPT_CLIENT_APP_NAME  = os.getenv("STCHATGPT_CLIENT_APP_NAME", "stm32-cube-client-app")
STCHATGPT_PERSONA          = os.getenv("STCHATGPT_PERSONA", "st_copilot")
STCHATGPT_REMOTE_USER      = os.getenv("STCHATGPT_REMOTE_USER", "").strip()
STCHATGPT_REASONING_EFFORT = os.getenv("STCHATGPT_REASONING_EFFORT", "none").strip().lower()

DEFAULT_LLM_PROVIDER    = os.getenv("LLM_PROVIDER", "auto").strip().lower()
OPENAI_FALLBACK_TO_OLLAMA = os.getenv("OPENAI_FALLBACK_TO_OLLAMA", "true").strip().lower() not in {"0", "false", "no", "off"}

MCP_TOOL_TIMEOUT_SECONDS       = int(os.getenv("MCP_TOOL_TIMEOUT_SECONDS", "90"))
MAX_TOOL_OUTPUT_CHARS          = int(os.getenv("MAX_TOOL_OUTPUT_CHARS", "20000"))
TOOLS_CATALOG_MAX_ITEMS_PER_GROUP = int(os.getenv("TOOLS_CATALOG_MAX_ITEMS_PER_GROUP", "50"))

# ============================================================
# GPU / CPU INFERENCE PROFILE
# ============================================================
OLLAMA_NUM_GPU    = int(os.getenv("OLLAMA_NUM_GPU",    "-1"))
OLLAMA_NUM_THREAD = int(os.getenv("OLLAMA_NUM_THREAD", "4"))
OLLAMA_NUM_KEEP   = int(os.getenv("OLLAMA_NUM_KEEP",   "5"))

# ============================================================
# STChatGPT runtime config
# ============================================================

RUNTIME_DIR              = Path(__file__).resolve().parent / "runtime"
STCHATGPT_RUNTIME_FILE   = RUNTIME_DIR / "stchatgpt_runtime.json"

DEFAULT_STCHATGPT_RUNTIME_CONFIG = {
    "api_key":          "",
    "base_url":         STCHATGPT_BASE_URL,
    "client_app_name":  STCHATGPT_CLIENT_APP_NAME,
    "persona":          STCHATGPT_PERSONA,
    "remote_user":      STCHATGPT_REMOTE_USER,
    "reasoning_effort": STCHATGPT_REASONING_EFFORT or "none",
}


def _normalize_string(value: Any, fallback: str = "") -> str:
    if value is None:
        return fallback
    s = str(value).strip()
    return s if s else fallback


def _mask_api_key(api_key: Optional[str]) -> str:
    if not api_key:
        return ""
    s = str(api_key).strip()
    if len(s) <= 8:
        return "********"
    return f"{s[:4]}…{s[-4:]}"


def load_stchatgpt_runtime_config() -> dict:
    config = dict(DEFAULT_STCHATGPT_RUNTIME_CONFIG)
    if STCHATGPT_RUNTIME_FILE.exists():
        try:
            with STCHATGPT_RUNTIME_FILE.open("r", encoding="utf-8") as f:
                stored = json.load(f)
            if isinstance(stored, dict):
                for key in config.keys():
                    if stored.get(key) not in (None, ""):
                        config[key] = _normalize_string(stored.get(key), config[key])
        except (OSError, ValueError) as e:
            logger.warning(
                f"Ignoring unreadable ST ChatGPT runtime config at {STCHATGPT_RUNTIME_FILE}: {e} "
                "— falling back to environment defaults."
            )
    config["api_key"]          = _normalize_string(config.get("api_key"), "")
    config["base_url"]         = _normalize_string(config.get("base_url"), STCHATGPT_BASE_URL).rstrip("/")
    config["client_app_name"]  = _normalize_string(config.get("client_app_name"), STCHATGPT_CLIENT_APP_NAME)
    config["persona"]          = _normalize_string(config.get("persona"), STCHATGPT_PERSONA)
    config["remote_user"]      = _normalize_string(config.get("remote_user"), STCHATGPT_REMOTE_USER)
    config["reasoning_effort"] = _normalize_string(config.get("reasoning_effort"), STCHATGPT_REASONING_EFFORT or "none").lower()
    return config


def save_stchatgpt_runtime_config(partial_config: dict) -> dict:
    current = load_stchatgpt_runtime_config()
    merged  = dict(current)
    partial_config = partial_config or {}
    for key in ("api_key", "base_url", "client_app_name", "persona", "remote_user", "reasoning_effort"):
        value = partial_config.get(key)
        if value is None:
            continue
        value = str(value).strip()
        if key == "api_key":
            if value:
                merged[key] = value
        elif value:
            merged[key] = value
    merged["base_url"]         = merged["base_url"].rstrip("/")
    merged["reasoning_effort"] = _normalize_string(merged.get("reasoning_effort"), "none").lower()
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with STCHATGPT_RUNTIME_FILE.open("w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    try:
        os.chmod(STCHATGPT_RUNTIME_FILE, 0o600)
    except OSError as e:
        logger.warning(
            f"Could not restrict permissions of {STCHATGPT_RUNTIME_FILE} to 0600: {e} "
            "— the stored API key may be readable by other users."
        )
    return merged


def resolve_provider(requested: Optional[str] = None) -> str:
    provider = (requested or DEFAULT_LLM_PROVIDER or "auto").strip().lower()
    if provider in {"ollama", "openai", "stchatgpt"}:
        return provider
    return "ollama"


def build_stchatgpt_auth_token(client_app_name, service, api_key, timestamp_seconds, nonce) -> str:
    raw = f"{client_app_name}_{service}_{api_key}_{timestamp_seconds}_{nonce}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


# ============================================================
# SCHEMAS
# ============================================================

class ChatRequest(BaseModel):
    message:  str
    provider: Literal["auto", "ollama", "openai", "stchatgpt"] = "auto"


class STChatGPTConfigRequest(BaseModel):
    api_key:          Optional[str] = None
    base_url:         Optional[str] = None
    client_app_name:  Optional[str] = None
    persona:          Optional[str] = None
    remote_user:      Optional[str] = None
    reasoning_effort: Optional[str] = None


class STChatGPTConfigResponse(BaseModel):
    configured:       bool
    api_key_masked:   str = ""
    base_url:         str
    client_app_name:  str
    persona:          str
    remote_user:      str
    reasoning_effort: str
    file_path:        str


class ProposedFix(BaseModel):
    job_name:        str
    script_type:     Literal["groovy", "bash"]
    old_script:      str
    new_script:      str
    explanation:     str
    detected_issues: Optional[List[str]] = None
    root_cause:      Optional[str] = None
    analysis:        Optional[str] = None


class ActionMeta(BaseModel):
    type:                  str
    label:                 str
    severity:              Literal["danger", "warning", "success", "info"] = "info"
    target:                Optional[str]       = None
    targets:               Optional[List[str]] = None
    build_numbers:         Optional[List[int]] = None
    requires_confirmation: bool                = False
    confirmation_text:     Optional[str]       = None
    status:                Optional[str]       = None
    job_name:              Optional[str]       = None


class ChatResponse(BaseModel):
    reply:        str
    proposed_fix: Optional[ProposedFix] = None
    action:       Optional[ActionMeta]  = None
    provider:     Optional[str]         = None
    tool_used:    Optional[str]         = None


class ApplyFixRequest(BaseModel):
    job_name:     str
    script_type:  Literal["groovy", "bash"]
    new_script:   str
    old_script:   Optional[str] = None
    auto_trigger: bool          = True


class ApplyFixResponse(BaseModel):
    status:  str
    message: str


class ToolListItem(BaseModel):
    name:        str
    description: Optional[str] = ""
    arguments:   Any           = None
    internal:    bool          = False


class ToolGroup(BaseModel):
    title: str
    tools: List[ToolListItem]


class ToolsCatalogResponse(BaseModel):
    source:       str
    generated_at: str
    tool_count:   int
    groups:       List[ToolGroup]
    raw_tools:    Optional[List[ToolListItem]] = None
    warning:      Optional[str] = None


# ============================================================
# INTERNAL TOOL SCHEMAS  (implementation registry — NOT routing)
#
# These are tools implemented as local REST calls (not via MCP server).
# Adding a tool here registers it as an internal tool.
# The LLM will see these alongside MCP tools in the unified catalog.
# ============================================================

INTERNAL_TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "deleteJob": {
        "description": "Permanently delete a Jenkins job by its full path. Destructive action. Requires explicit confirmation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullName": {"type": "string", "description": "Full path of the Jenkins job"},
                "confirm":     {"type": "boolean", "description": "Must be true to confirm deletion"},
            },
            "required": ["jobFullName"],
        },
    },
    "disableJob": {
        "description": "Disable a Jenkins job so it no longer runs.",
        "inputSchema": {
            "type": "object",
            "properties": {"jobFullName": {"type": "string", "description": "Full path of the Jenkins job"}},
            "required": ["jobFullName"],
        },
    },
    "enableJob": {
        "description": "Re-enable a previously disabled Jenkins job.",
        "inputSchema": {
            "type": "object",
            "properties": {"jobFullName": {"type": "string", "description": "Full path of the Jenkins job"}},
            "required": ["jobFullName"],
        },
    },
    "wipeJobWorkspace": {
        "description": "Wipe the workspace of a Jenkins job. Destructive. Requires explicit confirmation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullName": {"type": "string", "description": "Full path of the Jenkins job"},
                "confirm":     {"type": "boolean", "description": "Must be true to confirm wipe"},
            },
            "required": ["jobFullName"],
        },
    },
    "triggerJobBuild": {
        "description": "Trigger a new build for a single Jenkins job.",
        "inputSchema": {
            "type": "object",
            "properties": {"jobFullName": {"type": "string", "description": "Full path of the Jenkins job"}},
            "required": ["jobFullName"],
        },
    },
    "triggerJobsBuilds": {
        "description": "Trigger builds for multiple Jenkins jobs at once.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullNames": {"type": "array", "items": {"type": "string"}, "description": "List of job full paths"},
            },
            "required": ["jobFullNames"],
        },
    },
    "deleteBuild": {
        "description": "Delete one specific build from a Jenkins job. Destructive. Requires explicit confirmation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullName":  {"type": "string",  "description": "Full path of the Jenkins job"},
                "buildNumber":  {"type": ["integer", "string", "null"], "description": "Build number to delete"},
                "confirm":      {"type": "boolean", "description": "Must be true to confirm deletion"},
            },
            "required": ["jobFullName"],
        },
    },
    "abortBuild": {
        "description": "Abort (stop) one running build of a Jenkins job. Requires explicit confirmation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullName":  {"type": "string",  "description": "Full path of the Jenkins job"},
                "buildNumber":  {"type": ["integer", "string", "null"], "description": "Build number to abort"},
                "confirm":      {"type": "boolean", "description": "Must be true to confirm abort"},
            },
            "required": ["jobFullName"],
        },
    },
    "deleteJobs": {
        "description": "Delete multiple Jenkins jobs. Destructive. Requires explicit confirmation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullNames": {"type": "array", "items": {"type": "string"}, "description": "List of job full paths"},
                "confirm":      {"type": "boolean", "description": "Must be true to confirm deletion"},
            },
            "required": ["jobFullNames"],
        },
    },
    "disableJobs": {
        "description": "Disable multiple Jenkins jobs at once.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullNames": {"type": "array", "items": {"type": "string"}, "description": "List of job full paths"},
            },
            "required": ["jobFullNames"],
        },
    },
    "enableJobs": {
        "description": "Re-enable multiple Jenkins jobs at once.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullNames": {"type": "array", "items": {"type": "string"}, "description": "List of job full paths"},
            },
            "required": ["jobFullNames"],
        },
    },
    "wipeJobWorkspaces": {
        "description": "Wipe workspaces of multiple Jenkins jobs. Destructive. Requires explicit confirmation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullNames": {"type": "array", "items": {"type": "string"}, "description": "List of job full paths"},
                "confirm":      {"type": "boolean", "description": "Must be true to confirm wipe"},
            },
            "required": ["jobFullNames"],
        },
    },
    "deleteBuilds": {
        "description": "Delete multiple build numbers from a Jenkins job. Destructive. Requires explicit confirmation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullName":  {"type": "string",  "description": "Full path of the Jenkins job"},
                "buildNumbers": {"type": "array", "items": {"type": ["integer", "string"]}, "description": "List of build numbers to delete"},
                "confirm":      {"type": "boolean", "description": "Must be true to confirm deletion"},
            },
            "required": ["jobFullName", "buildNumbers"],
        },
    },
    "abortBuilds": {
        "description": "Abort multiple builds from a Jenkins job. Requires explicit confirmation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullName":  {"type": "string",  "description": "Full path of the Jenkins job"},
                "buildNumbers": {"type": "array", "items": {"type": ["integer", "string"]}, "description": "List of build numbers to abort"},
                "confirm":      {"type": "boolean", "description": "Must be true to confirm abort"},
            },
            "required": ["jobFullName", "buildNumbers"],
        },
    },
    # ── Read-only internal query tools ──────────────────────────────────────
    "getLastFailedBuild": {
        "description": "Get details (number, timestamp, duration, URL) of the most recently failed build of a Jenkins job.",
        "inputSchema": {
            "type": "object",
            "properties": {"jobFullName": {"type": "string", "description": "Full path of the Jenkins job"}},
            "required": ["jobFullName"],
        },
    },
    "getLastSuccessfulBuild": {
        "description": "Get details (number, timestamp, duration, URL) of the most recently successful build of a Jenkins job.",
        "inputSchema": {
            "type": "object",
            "properties": {"jobFullName": {"type": "string", "description": "Full path of the Jenkins job"}},
            "required": ["jobFullName"],
        },
    },
    "getBuildHistory": {
        "description": "Get the recent build history of a Jenkins job — last N builds with result, duration, and timestamp.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullName": {"type": "string",  "description": "Full path of the Jenkins job"},
                "count":       {"type": "integer", "description": "Number of recent builds to return (default 10)"},
            },
            "required": ["jobFullName"],
        },
    },
    "getJobHealthReport": {
        "description": "Get health/reliability statistics for a Jenkins job: success rate, consecutive failures, avg duration, trend.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullName": {"type": "string",  "description": "Full path of the Jenkins job"},
                "sampleSize":  {"type": "integer", "description": "Number of recent builds to sample (default 10)"},
            },
            "required": ["jobFullName"],
        },
    },
    "getRunningBuilds": {
        "description": "List all currently running (in-progress) builds across all jobs, or for a specific job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "jobFullName": {"type": "string", "description": "Optional: filter by job name"},
            },
            "required": [],
        },
    },
    "getFailingSince": {
        "description": "Determine since which build a Jenkins job has been continuously failing — the failure streak start.",
        "inputSchema": {
            "type": "object",
            "properties": {"jobFullName": {"type": "string", "description": "Full path of the Jenkins job"}},
            "required": ["jobFullName"],
        },
    },
}

# Implementation registries (used by execute_any_tool — NOT for routing logic)
INTERNAL_QUERY_TOOLS = {
    "getLastFailedBuild",
    "getLastSuccessfulBuild",
    "getBuildHistory",
    "getJobHealthReport",
    "getRunningBuilds",
    "getFailingSince",
}

DESTRUCTIVE_INTERNAL_TOOLS = {
    "deleteJob", "deleteJobs",
    "deleteBuild", "deleteBuilds",
    "abortBuild", "abortBuilds",
    "wipeJobWorkspace", "wipeJobWorkspaces",
}

# ============================================================
# GENERAL HELPERS
# ============================================================

_HEX_DIGITS = set("0123456789abcdefABCDEF")


def strip_markdown_fences(text: str) -> str:
    if not text:
        return ""
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    return s


def extract_first_json_object(text: str) -> Optional[str]:
    if not text:
        return None
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start: idx + 1]
    return None


def repair_model_json_text(text: str) -> str:
    if not text:
        return ""
    return (text.replace("\\${", "${")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2018", "'").replace("\u2019", "'"))


def escape_raw_control_chars_in_strings(text: str) -> str:
    if not text:
        return ""
    out = []
    in_string = False
    escape = False
    for ch in text:
        if in_string:
            if escape:
                out.append(ch); escape = False; continue
            if ch == "\\":
                out.append(ch); escape = True; continue
            if ch == '"':
                out.append(ch); in_string = False; continue
            if ch == "\n":  out.append("\\n");  continue
            if ch == "\r":  out.append("\\r");  continue
            if ch == "\t":  out.append("\\t");  continue
            if ord(ch) < 0x20:
                out.append(f"\\u{ord(ch):04x}"); continue
            out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_string = True
    return "".join(out)


def escape_invalid_json_escapes(text: str) -> str:
    if not text:
        return ""
    out = []
    in_string = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if not in_string:
            out.append(ch)
            if ch == '"':
                in_string = True
            i += 1
            continue
        if ch == "\\":
            if i + 1 >= n:
                out.append("\\\\"); i += 1; continue
            nxt = text[i + 1]
            if nxt in ['"', "\\", "/", "b", "f", "n", "r", "t"]:
                out.append("\\" + nxt); i += 2; continue
            if nxt == "u" and i + 5 < n and all(c in _HEX_DIGITS for c in text[i + 2:i + 6]):
                out.append("\\u" + text[i + 2:i + 6]); i += 6; continue
            out.append("\\\\"); i += 1; continue
        out.append(ch)
        if ch == '"':
            in_string = False
        i += 1
    return "".join(out)


def parse_model_json(text: str) -> dict:
    if not text:
        raise ValueError("Empty model response")
    cleaned = strip_markdown_fences(text).strip().replace("\ufeff", "")
    blob = extract_first_json_object(cleaned) or cleaned
    blob = repair_model_json_text(blob)
    blob = escape_raw_control_chars_in_strings(blob)
    blob = escape_invalid_json_escapes(blob)
    try:
        return json.loads(blob)
    except json.JSONDecodeError as first_err:
        try:
            from json_repair import repair_json  # type: ignore
        except ImportError:
            logger.warning("Model returned invalid JSON and json_repair is not installed; cannot repair.")
            raise
        try:
            repaired = repair_json(blob)
            repaired = escape_raw_control_chars_in_strings(repaired)
            return json.loads(repaired)
        except (ValueError, TypeError) as repair_err:
            logger.warning(f"json_repair could not fix the model JSON: {repair_err}")
            raise first_err from repair_err


def truncate_text(text: str, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if not text:
        return ""
    text = str(text)
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n\n...[truncated]...\n\n" + text[-tail:]


def extract_error_excerpt(text: str, max_lines: int = 160) -> str:
    if not text:
        return ""
    lines = str(text).splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    patterns = [
        r"(error|exception|failed|failure|invalid|cannot|unable|traceback|syntax error)",
        r"Finished: FAILURE",
        r"org\.codehaus",
        r"Caused by:",
    ]
    for i, line in enumerate(lines):
        if any(re.search(pat, line, flags=re.IGNORECASE) for pat in patterns):
            start = max(0, i - 20)
            end   = min(len(lines), i + 80)
            return "\n".join(lines[start:end])
    return "\n".join(lines[-max_lines:])


def to_bool(value) -> bool:
    if isinstance(value, bool):    return value
    if value is None:              return False
    if isinstance(value, (int, float)): return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "on"}
    return False


def looks_like_json_text(text: str) -> bool:
    if not text:
        return False
    s = text.strip()
    return (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]"))


def pretty_json_value(value, indent: int = 0) -> str:
    pad = "  " * indent
    if isinstance(value, dict):
        lines = []
        for key, val in value.items():
            if isinstance(val, (dict, list)):
                lines.append(f"{pad}{key}:")
                nested = pretty_json_value(val, indent + 1)
                if nested:
                    lines.append(nested)
            else:
                lines.append(f"{pad}{key}: {val}")
        return "\n".join(lines)
    if isinstance(value, list):
        if not value:
            return f"{pad}(empty list)"
        if all(not isinstance(item, (dict, list)) for item in value):
            return f"{pad}" + ", ".join(str(item) for item in value)
        lines = []
        for idx, item in enumerate(value, 1):
            lines.append(f"{pad}- Item {idx}:")
            nested = pretty_json_value(item, indent + 1)
            if nested:
                lines.append(nested)
        return "\n".join(lines)
    return f"{pad}{value}"


def sanitize_user_input(text: str) -> str:
    if not text:
        return ""
    cleaned_lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if re.match(r"^(?:PS\s+)?[A-Za-z]:\\.*?>", s):
            continue
        if re.match(r"^&\s*[A-Za-z]:\\.*?Activate\.ps1\b", s, flags=re.IGNORECASE):
            continue
        if re.match(r"^(?:cd|python|pip|uvicorn|npm|yarn|docker|git)\b", s, flags=re.IGNORECASE):
            continue
        s = re.sub(r"^\s*\+\s*", "", s)
        if s:
            cleaned_lines.append(s)
    cleaned = "\n".join(cleaned_lines).strip()
    return cleaned or text.strip()


def clean_job_name(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip().strip("`")
    if not s:
        return None
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1].strip()
    s = re.sub(r"^(?:the\s+)?job\s+named\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^(?:the\s+)?job\s+",         "", s, flags=re.IGNORECASE)
    s = s.rstrip(".,;:!?")
    return s or None


def _as_list(value) -> List:
    if value is None:           return []
    if isinstance(value, list): return value
    if isinstance(value, tuple): return list(value)
    if isinstance(value, str) and "," in value:
        return [x.strip() for x in value.split(",") if x.strip()]
    return [value]


def summarize_list(items: List[str], max_items: int = 8) -> str:
    if not items:
        return "none"
    items = [str(x) for x in items if str(x).strip()]
    if len(items) <= max_items:
        return ", ".join(items)
    return ", ".join(items[:max_items]) + f" +{len(items) - max_items} more"


def contains_explicit_confirmation(text: str) -> bool:
    if not text:
        return False
    normalized = sanitize_user_input(text).strip().strip("`").lower()
    patterns = [
        r"^\s*confirm\b", r"^\s*i\s+confirm\b", r"^\s*yes,?\s*confirm\b",
        r"^\s*proceed\b", r"^\s*go ahead\b",   r"^\s*do it\b",
        r"^\s*yes\b",     r"^\s*ok\b",          r"^\s*okay\b",
        r"^\s*please continue\b",
    ]
    return any(re.search(pat, normalized) for pat in patterns)


def contains_console_log_markers(text: str) -> bool:
    if not text:
        return False
    patterns = [
        r"^\s*INFO:", r"^\s*ERROR:", r"Traceback \$most recent call last\$:",
        r"Finished: FAILURE", r"org\.codehaus", r"at .*ErrorCollector",
        r"^\s*\^", r"^\s*1 error", r"^\s*Caused by:", r"^\s*at\s+",
    ]
    return any(re.search(pat, text, flags=re.IGNORECASE | re.MULTILINE) for pat in patterns)


def looks_like_full_groovy_pipeline(script: str) -> bool:
    if not script:
        return False
    s = script.strip()
    return bool(
        re.search(r"\bpipeline\s*\{", s) or
        re.search(r"\bnode\s*\(",    s) or
        re.search(r"\@Library\s*\(", s)
    )


def sanitize_script_text(text: str) -> str:
    if not text:
        return ""
    cleaned = text.strip().replace("\r\n", "\n").replace("\r", "\n")
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    cleaned = re.sub(r"(?m)^(?:PS\s+)?[A-Za-z]:\\.*?>\s*", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*\+\s*", "", cleaned)
    cleaned = re.sub(r"\\(?=\$\{)", "", cleaned)
    return cleaned.strip()


def is_complete_fix_payload(pf: dict) -> bool:
    if not pf:
        return False
    for key in ["job_name", "script_type", "old_script", "new_script", "explanation"]:
        value = pf.get(key)
        if value is None:
            return False
        if isinstance(value, str) and not value.strip():
            return False
    old_n = sanitize_script_text(pf.get("old_script", ""))
    new_n = sanitize_script_text(pf.get("new_script", ""))
    if old_n == new_n:
        return False
    return True


def normalize_build_number(value):
    if value is None:       return None
    if isinstance(value, int): return value
    if isinstance(value, str):
        s = value.strip()
        if not s:      return None
        if s.isdigit(): return int(s)
        return s
    return value


def coerce_build_selector(build_number) -> str:
    if build_number is None:  return "lastBuild"
    if isinstance(build_number, str):
        s = build_number.strip()
        if not s: return "lastBuild"
        if s.lower() in {"last", "lastbuild", "latest"}: return "lastBuild"
        return s
    if isinstance(build_number, int): return str(build_number)
    return str(build_number)


def normalize_admin_tool_args(tool_name: str, tool_args: dict) -> dict:
    if not isinstance(tool_args, dict):
        tool_args = {}
    out = dict(tool_args)
    if "jobFullNames" in out:
        raw = out.get("jobFullNames")
        if isinstance(raw, list):
            out["jobFullNames"] = [clean_job_name(j) for j in raw if j]
        elif isinstance(raw, str):
            out["jobFullNames"] = [j.strip() for j in raw.split(",") if j.strip()]
    if "jobFullName" in out and out.get("jobFullName") is not None:
        out["jobFullName"] = clean_job_name(out.get("jobFullName"))
    if "buildNumbers" in out:
        raw = out.get("buildNumbers")
        if isinstance(raw, list):
            out["buildNumbers"] = [normalize_build_number(b) for b in raw]
    if "buildNumber" in out:
        out["buildNumber"] = normalize_build_number(out.get("buildNumber"))
    return out


def render_tool_output_hint(tool_name: str, output: str) -> str:
    text = truncate_text(output, max_chars=12000).strip()
    if not text:
        return ""

    def _list_to_text(value):
        if isinstance(value, list):
            if not value: return "none"
            return ", ".join(str(x) for x in value)
        if value is None: return "none"
        return str(value)

    if looks_like_json_text(text):
        try:
            parsed = json.loads(text)
            if tool_name == "getStatus" and isinstance(parsed, dict):
                quiet_mode = "enabled" if parsed.get("Quiet Mode") else "disabled"
                monitors   = _list_to_text(parsed.get("Active administrative monitors", []))
                clouds     = _list_to_text(parsed.get("Defined clouds that can provide agents (any label)", []))
                return "\n".join([
                    "Jenkins health snapshot:",
                    f"- Quiet mode: {quiet_mode}",
                    f"- Full queue size: {parsed.get('Full Queue Size')}",
                    f"- Buildable queue size: {parsed.get('Buildable Queue Size')}",
                    f"- Available executors: {parsed.get('Available executors (any label)')}",
                    f"- Active administrative monitors: {monitors}",
                    f"- Clouds that can provide agents: {clouds}",
                ])
            return pretty_json_value(parsed)
        except (ValueError, TypeError) as e:
            logger.debug(f"Tool output for '{tool_name}' looked like JSON but could not be rendered: {e}")
    return text


# ============================================================
# LLM CALLS
# ============================================================

async def ollama_chat(messages, *, temperature: float, num_ctx: int, num_thread: int) -> str:
    async with httpx.AsyncClient(timeout=None) as http_client:
        res = await http_client.post(
            OLLAMA_API_URL,
            json={
                "model":   MODEL_NAME,
                "messages": messages,
                "stream":  False,
                "options": {
                    "num_gpu":    OLLAMA_NUM_GPU,
                    "num_keep":   OLLAMA_NUM_KEEP,
                    "num_thread": num_thread,
                    "num_ctx":    num_ctx,
                    "temperature": temperature,
                },
            },
        )
        try:
            res.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise UpstreamServiceError(f"Ollama request failed — {describe_http_error(e)}") from e
        try:
            data = res.json()
        except ValueError as e:
            raise UpstreamServiceError(f"Ollama returned a non-JSON response: {e}") from e
        if not isinstance(data, dict):
            raise UpstreamServiceError(f"Ollama returned an unexpected payload type: {type(data).__name__}")
        return str(data.get("message", {}).get("content", "") or "").strip()


async def openai_chat(
    messages,
    *,
    temperature: float,
    response_format: str = "text",
    max_response_tokens: int = 4096,
    reasoning_effort: Optional[str] = None,
) -> str:
    runtime_cfg      = load_stchatgpt_runtime_config()
    api_key          = runtime_cfg.get("api_key", "").strip()
    base_url         = runtime_cfg.get("base_url", STCHATGPT_BASE_URL).rstrip("/")
    client_app_name  = runtime_cfg.get("client_app_name", STCHATGPT_CLIENT_APP_NAME).strip()
    persona          = runtime_cfg.get("persona", STCHATGPT_PERSONA).strip()
    remote_user      = runtime_cfg.get("remote_user", "").strip()
    resolved_effort  = (reasoning_effort or runtime_cfg.get("reasoning_effort") or "none").strip().lower()

    if not api_key:
        raise ConfigurationError(
            "ST ChatGPT API key is not configured. Open the ST ChatGPT popup and save the runtime config."
        )

    nonce           = uuid.uuid4().hex
    timestamp_s     = int(time.time())
    timestamp_ms    = int(time.time() * 1000)
    auth_token      = build_stchatgpt_auth_token(client_app_name, "chat", api_key, timestamp_s, nonce)

    payload = {
        "version":           1,
        "clientAppName":     client_app_name,
        "timestamp":         timestamp_ms,
        "service":           "chat",
        "temperature":       temperature,
        "maxResponseTokens": max_response_tokens,
        "responseFormat":    response_format,
        "reasoningEffort":   resolved_effort,
        "persona":           persona,
        "messages":          messages,
    }
    if remote_user:
        payload["remoteUser"] = remote_user

    headers = {
        "stchatgpt-auth-nonce": nonce,
        "stchatgpt-auth-token": auth_token,
        "Content-Type":         "application/json",
        "Accept":               "application/json",
    }

    async with httpx.AsyncClient(timeout=None) as client:
        res = await client.post(base_url, json=payload, headers=headers)
        try:
            res.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise UpstreamServiceError(f"ST ChatGPT request failed — {describe_http_error(e)}") from e
        try:
            data = res.json()
        except ValueError as e:
            raise UpstreamServiceError(f"ST ChatGPT returned a non-JSON response: {e}") from e
        if isinstance(data, dict) and data.get("errorMessage"):
            raise UpstreamServiceError(f"ST ChatGPT API error {data.get('errorCode')}: {data.get('errorMessage')}")
        completion = data.get("completion", "") if isinstance(data, dict) else ""
        return str(completion).strip()


async def llm_chat(
    messages,
    *,
    temperature: float,
    num_ctx: int = 4096,
    num_thread: int = 7,
    provider: Optional[str] = None,
    response_format: str = "text",
    max_response_tokens: int = 4096,
    reasoning_effort: Optional[str] = None,
) -> str:
    provider = resolve_provider(provider)
    try:
        if provider in {"openai", "stchatgpt"}:
            return await openai_chat(
                messages,
                temperature=temperature,
                response_format=response_format,
                max_response_tokens=max_response_tokens,
                reasoning_effort=reasoning_effort,
            )
        return await ollama_chat(messages, temperature=temperature, num_ctx=num_ctx, num_thread=num_thread)
    except Exception as e:
        logger.error(f"LLM call failed (provider={provider}): {e}", exc_info=True)
        if provider in {"openai", "stchatgpt"} and OPENAI_FALLBACK_TO_OLLAMA:
            logger.warning("ST ChatGPT failed; falling back to Ollama.")
            try:
                return await ollama_chat(messages, temperature=temperature, num_ctx=num_ctx, num_thread=num_thread)
            except Exception as fallback_err:
                raise UpstreamServiceError(
                    f"ST ChatGPT failed ({e}) and the Ollama fallback also failed ({fallback_err})."
                ) from fallback_err
        if provider in {"openai", "stchatgpt"}:
            raise UpstreamServiceError(
                f"ST ChatGPT inference failed ({e}). Switch to Local (Ollama) mode or check ST network/API access."
            ) from e
        raise


# ============================================================
# JENKINS REST HELPERS
# ============================================================

def _job_path_from_full_name(job_full_name: str) -> str:
    parts = job_full_name.strip("/").split("/")
    return "/job/" + "/job/".join(parts)


async def _get_crumb_headers(client: httpx.AsyncClient) -> dict:
    auth_header = os.getenv("JENKINS_AUTH")
    if not auth_header:
        return {}
    try:
        res = await client.get(
            f"{JENKINS_BASE_URL}/crumbIssuer/api/json",
            headers={"Authorization": auth_header},
        )
        if res.status_code != 200:
            logger.warning(
                f"Jenkins crumb issuer returned HTTP {res.status_code}; continuing without a CSRF crumb "
                "— POST requests may be rejected with 403."
            )
            return {}
        data = res.json()
        return {data["crumbRequestField"]: data["crumb"]}
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        logger.warning(
            f"Could not obtain a Jenkins CSRF crumb ({e}); continuing without one "
            "— POST requests may be rejected with 403."
        )
        return {}


async def _jenkins_post(path: str, content: Optional[bytes] = None):
    auth_header = os.getenv("JENKINS_AUTH")
    if not auth_header:
        raise ConfigurationError("JENKINS_AUTH environment variable is not set")
    url = f"{JENKINS_BASE_URL}{path}"
    async with httpx.AsyncClient() as client:
        headers = {"Authorization": auth_header}
        headers.update(await _get_crumb_headers(client))
        res = await client.post(url, headers=headers, content=content)
        if res.status_code in (200, 201, 202, 204, 301, 302, 303, 307, 308):
            return res
        res.raise_for_status()
        return res


async def get_job_config_xml(job_full_name: str) -> str:
    auth_header = os.getenv("JENKINS_AUTH")
    if not auth_header:
        raise ConfigurationError("JENKINS_AUTH environment variable is not set")
    job_path = _job_path_from_full_name(job_full_name)
    url = f"{JENKINS_BASE_URL}{job_path}/config.xml"
    async with httpx.AsyncClient() as client:
        res = await client.get(url, headers={"Authorization": auth_header})
        res.raise_for_status()
        return res.content.decode("utf-8", errors="replace")


async def update_job_config_xml(job_full_name: str, new_config_xml: str):
    auth_header = os.getenv("JENKINS_AUTH")
    if not auth_header:
        raise ConfigurationError("JENKINS_AUTH environment variable is not set")
    job_path = _job_path_from_full_name(job_full_name)
    url = f"{JENKINS_BASE_URL}{job_path}/config.xml"
    async with httpx.AsyncClient() as client:
        headers = {"Authorization": auth_header, "Content-Type": "application/xml"}
        headers.update(await _get_crumb_headers(client))
        res = await client.post(url, headers=headers, content=new_config_xml.encode("utf-8"))
        res.raise_for_status()


async def trigger_job_build(job_full_name: str):
    job_path = _job_path_from_full_name(job_full_name)
    await _jenkins_post(f"{job_path}/build")


def finalize_bulk_result(summary: str, results: List[str], *, ok: int) -> str:
    """Return the aggregated report, or raise when every target failed.

    Partial failures stay in the report so the caller sees which targets failed;
    a total failure is escalated so it is never reported as a success.
    """
    body = summary + "\n" + "\n".join(results)
    if results and ok == 0:
        if any(r.startswith("[DENIED]") for r in results):
            raise PermissionError(body)
        raise UpstreamServiceError(body)
    return body


async def trigger_jobs_builds(job_full_names: List[str]) -> str:
    results = []
    ok = 0
    for job in job_full_names:
        try:
            await trigger_job_build(job)
            ok += 1
            results.append(f"[OK] Triggered build for job '{job}'")
        except Exception as e:
            logger.warning(f"Triggering build for job '{job}' failed: {e}")
            results.append(f"[FAILED] Job '{job}': {e}")
    return finalize_bulk_result(
        f"Triggered {ok}/{len(job_full_names)} build(s).", results, ok=ok
    )


async def delete_job(job_full_name: str):
    job_path = _job_path_from_full_name(job_full_name)
    await _jenkins_post(f"{job_path}/doDelete")


async def disable_job(job_full_name: str):
    job_path = _job_path_from_full_name(job_full_name)
    await _jenkins_post(f"{job_path}/disable")


async def enable_job(job_full_name: str):
    job_path = _job_path_from_full_name(job_full_name)
    await _jenkins_post(f"{job_path}/enable")


async def wipe_job_workspace(job_full_name: str):
    job_path = _job_path_from_full_name(job_full_name)
    await _jenkins_post(f"{job_path}/doWipeOutWorkspace")


async def delete_build(job_full_name: str, build_number=None):
    job_path = _job_path_from_full_name(job_full_name)
    selector = coerce_build_selector(build_number)
    await _jenkins_post(f"{job_path}/{selector}/doDelete")


async def abort_build(job_full_name: str, build_number=None):
    job_path = _job_path_from_full_name(job_full_name)
    selector = coerce_build_selector(build_number)
    await _jenkins_post(f"{job_path}/{selector}/stop")


async def get_build_console_text(job_full_name: str, build_number=None) -> str:
    auth_header = os.getenv("JENKINS_AUTH")
    if not auth_header:
        raise ConfigurationError("JENKINS_AUTH environment variable is not set")
    selector = coerce_build_selector(build_number)
    job_path  = _job_path_from_full_name(job_full_name)
    url = f"{JENKINS_BASE_URL}{job_path}/{selector}/consoleText"
    timeout = httpx.Timeout(connect=30.0, read=None, write=None, pool=None)
    async with httpx.AsyncClient(timeout=timeout) as client:
        res = await client.get(url, headers={"Authorization": auth_header, "Accept": "text/plain"})
        res.raise_for_status()
        return res.text


async def get_job_info_rest(job_full_name: str) -> dict:
    auth_header = os.getenv("JENKINS_AUTH")
    if not auth_header:
        raise ConfigurationError("JENKINS_AUTH environment variable is not set")
    job_path = _job_path_from_full_name(job_full_name)
    fields = (
        "name,displayName,description,buildable,color,healthReport,"
        "lastBuild[number,result,duration,timestamp,url,building],"
        "lastFailedBuild[number,result,duration,timestamp,url],"
        "lastSuccessfulBuild[number,result,duration,timestamp,url],"
        "lastStableBuild[number,result,duration,timestamp,url],"
        "firstBuild[number,timestamp]"
    )
    url = f"{JENKINS_BASE_URL}{job_path}/api/json?tree={fields}"
    async with httpx.AsyncClient(timeout=30.0) as client:
        res = await client.get(url, headers={"Authorization": auth_header})
        res.raise_for_status()
        return res.json()


async def get_builds_history_rest(job_full_name: str, count: int = 10) -> list:
    auth_header = os.getenv("JENKINS_AUTH")
    if not auth_header:
        raise ConfigurationError("JENKINS_AUTH environment variable is not set")
    count    = max(1, min(count, 100))
    job_path = _job_path_from_full_name(job_full_name)
    fields   = f"builds[number,result,duration,timestamp,url,building]{{0,{count}}}"
    url      = f"{JENKINS_BASE_URL}{job_path}/api/json?tree={fields}"
    async with httpx.AsyncClient(timeout=30.0) as client:
        res = await client.get(url, headers={"Authorization": auth_header})
        res.raise_for_status()
        return res.json().get("builds", [])


async def get_running_builds_rest(job_full_name: Optional[str] = None) -> list:
    auth_header = os.getenv("JENKINS_AUTH")
    if not auth_header:
        raise ConfigurationError("JENKINS_AUTH environment variable is not set")
    if job_full_name:
        job_path = _job_path_from_full_name(job_full_name)
        fields   = "builds[number,url,building,timestamp,duration,estimatedDuration]{0,10}"
        url      = f"{JENKINS_BASE_URL}{job_path}/api/json?tree={fields}"
        async with httpx.AsyncClient(timeout=30.0) as client:
            res  = await client.get(url, headers={"Authorization": auth_header})
            res.raise_for_status()
            data = res.json()
        running = [b for b in data.get("builds", []) if b.get("building")]
        for b in running:
            b["jobName"] = job_full_name
        return running
    else:
        url = (
            f"{JENKINS_BASE_URL}/computer/api/json?tree="
            "computer[executors[currentExecutable[number,url,timestamp,estimatedDuration,fullDisplayName]]]"
        )
        async with httpx.AsyncClient(timeout=30.0) as client:
            res  = await client.get(url, headers={"Authorization": auth_header})
            res.raise_for_status()
            data = res.json()
        running = []
        for computer in data.get("computer", []):
            for executor in computer.get("executors", []):
                ce = executor.get("currentExecutable")
                if ce:
                    running.append(ce)
        return running


# ============================================================
# SCRIPT HELPERS
# ============================================================

def extract_inline_pipeline_script(config_xml: str) -> str:
    root        = ET.fromstring(config_xml)
    definition  = root.find("definition")
    if definition is None:
        raise ValueError("No <definition> element found in config.xml")
    script_elem = definition.find("script")
    if script_elem is None or script_elem.text is None:
        raise ValueError("No inline <script> content found in config.xml")
    return script_elem.text


def extract_freestyle_shell_script(config_xml: str) -> str:
    root = ET.fromstring(config_xml)
    elem = root.find("./builders/hudson.tasks.Shell/command")
    if elem is None or elem.text is None:
        raise ValueError("No freestyle shell command found in config.xml")
    return elem.text


def extract_job_script_and_type(config_xml: str) -> Tuple[str, str]:
    failures = []
    try:
        return "groovy", extract_inline_pipeline_script(config_xml)
    except (ValueError, ET.ParseError) as e:
        failures.append(f"pipeline: {e}")
    try:
        return "bash", extract_freestyle_shell_script(config_xml)
    except (ValueError, ET.ParseError) as e:
        failures.append(f"freestyle shell: {e}")
    raise ValueError(
        "Unable to extract a supported Jenkins script from config.xml (" + "; ".join(failures) + ")"
    )


def update_pipeline_script_in_config(config_xml: str, new_script: str) -> str:
    root        = ET.fromstring(config_xml)
    definition  = root.find("definition")
    if definition is None:
        raise ValueError("No <definition> element found in config.xml")
    script_elem = definition.find("script")
    if script_elem is None:
        raise ValueError("No <script> element found inside <definition>")
    script_elem.text = new_script
    return ET.tostring(root, encoding="unicode")


def update_freestyle_shell_in_config(config_xml: str, new_command: str) -> str:
    root = ET.fromstring(config_xml)
    elem = root.find("./builders/hudson.tasks.Shell/command")
    if elem is None:
        raise ValueError("No <hudson.tasks.Shell><command> found in config.xml")
    elem.text = new_command
    return ET.tostring(root, encoding="unicode")


def patch_inline_groovy_script(current_script: str, old_fragment: str, new_fragment: str) -> str:
    current = sanitize_script_text(current_script)
    old_f   = sanitize_script_text(old_fragment)
    new_f   = sanitize_script_text(new_fragment)
    if looks_like_full_groovy_pipeline(new_f):
        return new_f
    if old_f and old_f in current:
        return current.replace(old_f, new_f, 1)
    old_tokens = old_f.split()
    new_tokens = new_f.split()
    min_len    = min(len(old_tokens), len(new_tokens))
    diff_idx   = None
    for i in range(min_len):
        if old_tokens[i] != new_tokens[i]:
            diff_idx = i
            break
    if diff_idx is not None:
        patched = re.sub(rf"\b{re.escape(old_tokens[diff_idx])}\b", new_tokens[diff_idx], current, count=1)
        if patched != current:
            return patched
    if old_tokens and new_tokens:
        patched = re.sub(rf"\b{re.escape(old_tokens[0])}\b", new_tokens[0], current, count=1)
        if patched != current:
            return patched
    raise ValueError(
        "Unable to safely patch the Groovy pipeline. Please provide the full corrected script."
    )


# ============================================================
# MCP HELPERS
# ============================================================

@asynccontextmanager
async def mcp_session_ctx():
    auth_header = os.getenv("JENKINS_AUTH")
    if not auth_header:
        raise ConfigurationError("JENKINS_AUTH environment variable is not set")
    headers = {"Authorization": auth_header, "Accept": "text/event-stream"}
    async with sse_client(JENKINS_MCP_URL, headers=headers, timeout=30.0) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


async def list_mcp_tools_payload() -> list:
    async with mcp_session_ctx() as session:
        result = await asyncio.wait_for(session.list_tools(), timeout=30.0)
        return getattr(result, "tools", []) or []


def build_schema_map_from_tools(tools: list) -> Dict[str, Dict[str, Any]]:
    schema_map: Dict[str, Dict[str, Any]] = {}
    for tool in tools:
        name   = getattr(tool, "name", None) or (tool.get("name") if isinstance(tool, dict) else None)
        desc   = getattr(tool, "description", "") or (tool.get("description") if isinstance(tool, dict) else "")
        schema = (
            getattr(tool, "inputSchema", None)
            or getattr(tool, "input_schema", None)
            or (tool.get("inputSchema") if isinstance(tool, dict) else None)
            or (tool.get("input_schema") if isinstance(tool, dict) else None)
            or {}
        )
        if name:
            schema_map[name] = {
                "description": desc,
                "inputSchema":  schema if isinstance(schema, dict) else {},
            }
    return schema_map


async def get_mcp_tools_inventory() -> Tuple[str, set, Dict[str, Dict[str, Any]]]:
    """Return (warning, tool_names, schema_map).

    `warning` is empty on success and describes the degradation otherwise, so
    callers can tell the user that only internal tools are available.
    """
    try:
        tools      = await list_mcp_tools_payload()
        schema_map = build_schema_map_from_tools(tools)
        if schema_map:
            return "", set(schema_map.keys()), schema_map
        warning = f"The Jenkins MCP server at {JENKINS_MCP_URL} returned an empty tool list."
        logger.warning(warning)
    except Exception as e:
        warning = f"Could not reach the Jenkins MCP server at {JENKINS_MCP_URL}: {e}"
        logger.warning(warning, exc_info=True)
    return warning, set(), {}


def extract_text_from_mcp_result(mcp_result) -> str:
    if mcp_result is None:
        return ""
    if isinstance(mcp_result, str):
        return mcp_result.strip()
    if isinstance(mcp_result, bytes):
        return mcp_result.decode("utf-8", errors="ignore").strip()
    if isinstance(mcp_result, dict):
        for key in ("text", "output", "result", "data", "structuredContent", "content"):
            if key in mcp_result and mcp_result[key] not in (None, "", [], {}):
                value = mcp_result[key]
                if isinstance(value, str):            return value.strip()
                if isinstance(value, (dict, list)):   return json.dumps(value, ensure_ascii=False, indent=2)
                return str(value).strip()
        try:
            return json.dumps(mcp_result, ensure_ascii=False, indent=2)
        except (TypeError, ValueError) as e:
            logger.debug(f"MCP dict result is not JSON-serializable ({e}); falling back to str().")
            return str(mcp_result).strip()
    for attr in ("text", "output", "result"):
        value = getattr(mcp_result, attr, None)
        if value not in (None, "", [], {}):
            if isinstance(value, str):           return value.strip()
            if isinstance(value, (dict, list)):  return json.dumps(value, ensure_ascii=False, indent=2)
            return str(value).strip()
    content = getattr(mcp_result, "content", None)
    if content not in (None, "", [], {}):
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if item is None: continue
                if isinstance(item, str):
                    s = item.strip()
                    if s: parts.append(s)
                    continue
                if isinstance(item, dict):
                    if item.get("text") not in (None, ""):
                        parts.append(str(item["text"]).strip()); continue
                    if item.get("content") not in (None, ""):
                        val = item["content"]
                        parts.append(json.dumps(val, ensure_ascii=False, indent=2) if isinstance(val, (dict, list)) else str(val).strip())
                        continue
                item_text = getattr(item, "text", None)
                if item_text not in (None, ""):
                    parts.append(str(item_text).strip())
            if parts:
                return "\n".join(p for p in parts if p)
        if isinstance(content, (dict, list)):
            return json.dumps(content, ensure_ascii=False, indent=2)
        return str(content).strip()
    try:
        return json.dumps(mcp_result, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError) as e:
        logger.debug(f"MCP result is not JSON-serializable ({e}); falling back to str().")
        return str(mcp_result).strip()


def normalize_mcp_tool_args(tool_name: str, tool_args: dict) -> dict:
    if not isinstance(tool_args, dict):
        tool_args = {}
    out = dict(tool_args)
    if "jobFullName" in out and out.get("jobFullName") is not None:
        out["jobFullName"] = clean_job_name(out.get("jobFullName"))
    if "buildNumber" in out:
        out["buildNumber"] = normalize_build_number(out.get("buildNumber"))
    return out


async def call_mcp_tool_safe(tool_name: str, tool_args: dict) -> str:
    tool_args = normalize_mcp_tool_args(tool_name, tool_args)
    if tool_name == "getBuildLog" and tool_args.get("jobFullName"):
        try:
            output = await get_build_console_text(tool_args["jobFullName"], tool_args.get("buildNumber"))
            return truncate_text(output)
        except ConfigurationError:
            raise
        except Exception as rest_err:
            logger.warning(f"REST fallback for getBuildLog failed, trying MCP: {rest_err}")
    try:
        async with mcp_session_ctx() as session:
            mcp_result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments=tool_args),
                timeout=MCP_TOOL_TIMEOUT_SECONDS,
            )
            output = extract_text_from_mcp_result(mcp_result)
            return truncate_text(output) if output else "The tool executed successfully, but Jenkins returned empty data."
    except Exception as e:
        logger.error(f"Error while executing tool {tool_name}: {e}", exc_info=True)
        if tool_name == "getBuildLog" and tool_args.get("jobFullName"):
            try:
                output = await get_build_console_text(tool_args["jobFullName"], tool_args.get("buildNumber"))
                return truncate_text(output)
            except Exception as rest_err:
                raise RuntimeError(f"Failed to fetch build log using MCP and REST fallback: {rest_err}") from e
        raise


# ============================================================
# MCP TOOLS CACHE
# ============================================================

MCP_TOOLS_CACHE_TTL_SECONDS = int(os.getenv("MCP_TOOLS_CACHE_TTL", "300"))
_mcp_tools_cache: Dict[str, Any] = {"data": None, "ts": 0.0}


async def get_mcp_tools_inventory_cached() -> Tuple[str, set, Dict[str, Dict[str, Any]]]:
    now    = time.time()
    cached = _mcp_tools_cache
    if cached["data"] is not None and (now - cached["ts"]) < MCP_TOOLS_CACHE_TTL_SECONDS:
        return cached["data"]
    result = await get_mcp_tools_inventory()
    if not result[2]:
        # Do not cache a degraded inventory: the next request should retry the MCP server.
        logger.warning("[MCP cache] Not caching empty inventory; will retry on next request.")
        return result
    _mcp_tools_cache["data"] = result
    _mcp_tools_cache["ts"]   = now
    logger.info(f"[MCP cache] Refreshed: {len(result[1])} tools (TTL={MCP_TOOLS_CACHE_TTL_SECONDS}s)")
    return result


async def invalidate_mcp_tools_cache() -> None:
    _mcp_tools_cache["data"] = None
    _mcp_tools_cache["ts"]   = 0.0
    logger.info("[MCP cache] Invalidated manually.")


# ============================================================
# ACTION META / CONFIRMATION
# ============================================================

def build_action_meta(
    tool_name: str,
    tool_args: dict,
    *,
    status: str = "success",
    requires_confirmation: bool = False,
    confirmation_text: Optional[str] = None,
) -> ActionMeta:
    tool_args     = normalize_admin_tool_args(tool_name, tool_args)
    job           = tool_args.get("jobFullName")
    jobs          = tool_args.get("jobFullNames") or []
    build_numbers = tool_args.get("buildNumbers") or []
    build_number  = tool_args.get("buildNumber")

    def _meta(type_, label, severity, target=None, targets=None, bns=None):
        return ActionMeta(
            type=type_, label=label, severity=severity,
            target=target, targets=targets, build_numbers=bns,
            requires_confirmation=requires_confirmation,
            confirmation_text=confirmation_text,
            status=status, job_name=job,
        )

    if tool_name == "deleteJob":          return _meta("delete_job",    "Delete job",         "danger",  f"Job: {job}")
    if tool_name == "triggerJobBuild":    return _meta("trigger_build", "Trigger build",      "success", f"Job: {job}")
    if tool_name == "triggerJobsBuilds":  return _meta("trigger_builds","Trigger builds",     "success", f"Jobs: {summarize_list(jobs)}", jobs)
    if tool_name == "deleteBuild":
        sel = coerce_build_selector(build_number)
        return _meta("delete_build", "Delete build", "danger", f"Build {sel} of job {job}", bns=[int(sel)] if str(sel).isdigit() else None)
    if tool_name == "abortBuild":
        sel = coerce_build_selector(build_number)
        return _meta("abort_build",  "Abort build",  "warning", f"Build {sel} of job {job}", bns=[int(sel)] if str(sel).isdigit() else None)
    if tool_name == "disableJob":         return _meta("disable_job",   "Disable job",        "warning", f"Job: {job}")
    if tool_name == "enableJob":          return _meta("enable_job",    "Enable job",         "success", f"Job: {job}")
    if tool_name == "wipeJobWorkspace":   return _meta("wipe_workspace","Wipe workspace",     "danger",  f"Job: {job}")
    if tool_name == "deleteJobs":         return _meta("delete_jobs",   "Delete jobs",        "danger",  f"Jobs: {summarize_list(jobs)}", jobs)
    if tool_name == "disableJobs":        return _meta("disable_jobs",  "Disable jobs",       "warning", f"Jobs: {summarize_list(jobs)}", jobs)
    if tool_name == "enableJobs":         return _meta("enable_jobs",   "Enable jobs",        "success", f"Jobs: {summarize_list(jobs)}", jobs)
    if tool_name == "wipeJobWorkspaces":  return _meta("wipe_workspaces","Wipe workspaces",   "danger",  f"Jobs: {summarize_list(jobs)}", jobs)
    if tool_name == "deleteBuilds":
        sel = [str(b) for b in build_numbers]
        return _meta("delete_builds","Delete builds","danger", f"Builds {summarize_list(sel)} of {job}", [f"{job}#{b}" for b in sel], [int(b) for b in sel if str(b).isdigit()])
    if tool_name == "abortBuilds":
        sel = [str(b) for b in build_numbers]
        return _meta("abort_builds", "Abort builds", "warning",f"Builds {summarize_list(sel)} of {job}", [f"{job}#{b}" for b in sel], [int(b) for b in sel if str(b).isdigit()])
    return _meta("admin_action", "Administrative action", "info", f"Job: {job}" if job else None, jobs if jobs else None)


def build_mcp_tool_action_meta(tool_name: str, tool_args: dict, *, status: str = "success") -> Optional[ActionMeta]:
    tool_args  = normalize_mcp_tool_args(tool_name, tool_args)
    job        = tool_args.get("jobFullName")
    build_num  = tool_args.get("buildNumber")
    queue_id   = tool_args.get("queueId")

    def _meta(type_, label, severity, target=None):
        return ActionMeta(type=type_, label=label, severity=severity, target=target,
                          status=status, requires_confirmation=False, job_name=job)

    if tool_name == "triggerBuild":    return _meta("trigger_build",  "Trigger build",   "success", f"Job: {job}")
    if tool_name == "rebuildBuild":
        sel = coerce_build_selector(build_num)
        return _meta("rebuild_build",  "Rebuild build",   "success", f"Build {sel} of job {job}")
    if tool_name == "replayBuild":
        sel = coerce_build_selector(build_num)
        return _meta("replay_build",   "Replay build",    "warning", f"Build {sel} of job {job}")
    if tool_name == "updateBuild":
        sel = coerce_build_selector(build_num)
        return _meta("update_build",   "Update build",    "info",    f"Build {sel} of job {job}")
    if tool_name == "getStatus":       return _meta("status_check",   "Jenkins status",  "info",    "Jenkins instance status")
    if tool_name == "whoAmI":          return _meta("whoami",         "Current user",    "info",    "Current authenticated user")
    if tool_name == "getQueueItem":    return _meta("queue_item",     "Queue item",      "info",    f"Queue item {queue_id}")
    if tool_name == "getJobs":         return _meta("list_jobs",      "List jobs",       "info",    None)
    return None


def build_confirmation_reply(tool_name: str, tool_args: dict) -> Tuple[str, ActionMeta]:
    tool_args = normalize_admin_tool_args(tool_name, tool_args)
    job       = tool_args.get("jobFullName")
    jobs      = tool_args.get("jobFullNames") or []
    bns       = tool_args.get("buildNumbers") or []
    bn        = tool_args.get("buildNumber")

    if tool_name == "deleteJob":
        ct    = f"confirm delete {job}"
        reply = f"I can delete Jenkins job '{job}', but this is a destructive action. Please confirm by replying: `{ct}`."
    elif tool_name == "deleteJobs":
        ct    = f"confirm delete jobs {summarize_list(jobs)}"
        reply = f"I can delete these Jenkins jobs: {summarize_list(jobs)}. Destructive. Please confirm: `{ct}`."
    elif tool_name == "deleteBuild":
        sel   = coerce_build_selector(bn)
        ct    = f"confirm delete build {sel} of {job}"
        reply = f"I can delete build '{sel}' of job '{job}'. Destructive. Please confirm: `{ct}`."
    elif tool_name == "deleteBuilds":
        sel   = summarize_list([str(b) for b in bns])
        ct    = f"confirm delete builds {sel} of {job}"
        reply = f"I can delete builds '{sel}' of job '{job}'. Destructive. Please confirm: `{ct}`."
    elif tool_name == "abortBuild":
        sel   = coerce_build_selector(bn)
        ct    = f"confirm abort build {sel} of {job}"
        reply = f"I can abort build '{sel}' of job '{job}'. Please confirm: `{ct}`."
    elif tool_name == "abortBuilds":
        sel   = summarize_list([str(b) for b in bns])
        ct    = f"confirm abort builds {sel} of {job}"
        reply = f"I can abort builds '{sel}' of job '{job}'. Please confirm: `{ct}`."
    elif tool_name == "wipeJobWorkspace":
        ct    = f"confirm wipe workspace of {job}"
        reply = f"I can wipe the workspace for job '{job}'. Destructive. Please confirm: `{ct}`."
    elif tool_name == "wipeJobWorkspaces":
        ct    = f"confirm wipe workspaces of {summarize_list(jobs)}"
        reply = f"I can wipe workspaces of: {summarize_list(jobs)}. Destructive. Please confirm: `{ct}`."
    else:
        ct    = "confirm"
        reply = "Please confirm the requested administrative action."

    action = build_action_meta(tool_name, tool_args, status="confirmation_required",
                               requires_confirmation=True, confirmation_text=ct)
    return reply, action


# ============================================================
# INTERNAL TOOL EXECUTION
# ============================================================

def _format_ts(timestamp_ms) -> str:
    if not timestamp_ms: return "unknown"
    try:
        import datetime
        dt = datetime.datetime.utcfromtimestamp(int(timestamp_ms) / 1000)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except (TypeError, ValueError, OSError, OverflowError) as e:
        logger.debug(f"Could not format timestamp {timestamp_ms!r}: {e}")
        return str(timestamp_ms)


def _format_duration(ms) -> str:
    if not ms: return "unknown"
    try:
        secs = int(ms) // 1000
        if secs < 60:   return f"{secs}s"
        mins = secs // 60; secs_r = secs % 60
        if mins < 60:   return f"{mins}m {secs_r}s"
        hrs  = mins // 60; mins_r = mins % 60
        return f"{hrs}h {mins_r}m"
    except (TypeError, ValueError) as e:
        logger.debug(f"Could not format duration {ms!r}: {e}")
        return str(ms)


async def execute_internal_query_tool(tool_name: str, tool_args: dict) -> str:
    job = tool_args.get("jobFullName")

    if tool_name == "getLastFailedBuild":
        if not job: raise ValueError("jobFullName is required")
        try:
            info = await get_job_info_rest(job)
        except httpx.HTTPStatusError as e:
            raise ValueError(f"Job '{job}' not found (HTTP {e.response.status_code}).") from e
        lfb = info.get("lastFailedBuild")
        if not lfb:
            return f"No failed build found for job '{job}'."
        return (f"Last failed build of '{job}':\n"
                f"  Build #:   {lfb.get('number','?')}\n"
                f"  Date/Time: {_format_ts(lfb.get('timestamp'))}\n"
                f"  Duration:  {_format_duration(lfb.get('duration'))}\n"
                f"  URL:       {lfb.get('url','')}")

    if tool_name == "getLastSuccessfulBuild":
        if not job: raise ValueError("jobFullName is required")
        try:
            info = await get_job_info_rest(job)
        except httpx.HTTPStatusError as e:
            raise ValueError(f"Job '{job}' not found (HTTP {e.response.status_code}).") from e
        lsb = info.get("lastSuccessfulBuild")
        if not lsb:
            return f"No successful build found for job '{job}'."
        return (f"Last successful build of '{job}':\n"
                f"  Build #:   {lsb.get('number','?')}\n"
                f"  Date/Time: {_format_ts(lsb.get('timestamp'))}\n"
                f"  Duration:  {_format_duration(lsb.get('duration'))}\n"
                f"  URL:       {lsb.get('url','')}")

    if tool_name == "getBuildHistory":
        if not job: raise ValueError("jobFullName is required")
        count = max(1, min(int(tool_args.get("count") or 10), 50))
        try:
            builds = await get_builds_history_rest(job, count)
        except httpx.HTTPStatusError as e:
            raise ValueError(f"Job '{job}' not found (HTTP {e.response.status_code}).") from e
        if not builds:
            return f"No builds found for job '{job}'."
        icons  = {"SUCCESS": "✅", "FAILURE": "❌", "UNSTABLE": "⚠️", "ABORTED": "🚫", "RUNNING": "🔄"}
        lines  = [f"Recent {len(builds)} build(s) for '{job}':"]
        for b in builds:
            result = b.get("result") or ("RUNNING" if b.get("building") else "UNKNOWN")
            lines.append(f"  {icons.get(result,'❓')} #{b.get('number','?')}  {result:<10}  "
                         f"{_format_ts(b.get('timestamp'))}  duration: {_format_duration(b.get('duration'))}")
        return "\n".join(lines)

    if tool_name == "getJobHealthReport":
        if not job: raise ValueError("jobFullName is required")
        sample = max(1, min(int(tool_args.get("sampleSize") or 10), 50))
        try:
            builds   = await get_builds_history_rest(job, sample)
            job_info = await get_job_info_rest(job)
        except httpx.HTTPStatusError as e:
            raise ValueError(f"Job '{job}' not found (HTTP {e.response.status_code}).") from e
        if not builds:
            return f"No builds available for '{job}' to compute health report."
        finished = [b for b in builds if not b.get("building") and b.get("result")]
        rc = {r: 0 for r in ("SUCCESS", "FAILURE", "UNSTABLE", "ABORTED")}
        total_dur = 0
        for b in finished:
            r = b.get("result", "UNKNOWN")
            rc[r] = rc.get(r, 0) + 1
            total_dur += b.get("duration") or 0
        total        = len(finished)
        success_rate = round(rc["SUCCESS"] / total * 100, 1) if total > 0 else 0.0
        avg_dur      = _format_duration(total_dur // total) if total > 0 else "N/A"
        streak = 0
        for b in builds:
            if b.get("building"): continue
            if b.get("result") == "FAILURE": streak += 1
            else: break
        hrs    = job_info.get("healthReport", [])
        scores = [hr.get("score") for hr in hrs if hr.get("score") is not None]
        lines  = [
            f"Health report for '{job}' (last {total} completed build(s)):",
            f"  ✅ SUCCESS:   {rc['SUCCESS']} ({success_rate}%)",
            f"  ❌ FAILURE:   {rc['FAILURE']}",
            f"  ⚠️  UNSTABLE:  {rc['UNSTABLE']}",
            f"  🚫 ABORTED:   {rc['ABORTED']}",
            f"  ⏱  Avg duration: {avg_dur}",
            f"  {'🔴' if streak else '🟢'} {'Current failure streak: ' + str(streak) + ' consecutive failure(s)' if streak else 'No current failure streak'}",
        ]
        if scores:
            lines.append(f"  Jenkins health score: {min(scores)}%")
        return "\n".join(lines)

    if tool_name == "getRunningBuilds":
        try:
            running = await get_running_builds_rest(job or None)
        except Exception as e:
            raise ValueError(f"Could not fetch running builds: {e}") from e
        if not running:
            return f"No builds currently running{' for job ' + job if job else ''}."
        lines = [f"Currently running build(s){' for ' + job if job else ''}:"]
        for b in running:
            name = b.get("fullDisplayName") or b.get("url") or "Unknown"
            lines.append(f"  🔄 {name}  (started: {_format_ts(b.get('timestamp'))}, estimated total: {_format_duration(b.get('estimatedDuration'))})")
        return "\n".join(lines)

    if tool_name == "getFailingSince":
        if not job: raise ValueError("jobFullName is required")
        try:
            builds = await get_builds_history_rest(job, 50)
        except httpx.HTTPStatusError as e:
            raise ValueError(f"Job '{job}' not found (HTTP {e.response.status_code}).") from e
        if not builds:
            return f"No builds found for job '{job}'."
        finished = [b for b in builds if not b.get("building") and b.get("result")]
        if not finished:
            return f"No completed builds found for job '{job}'."
        if finished[0].get("result") != "FAILURE":
            return (f"Job '{job}' is NOT currently in a failure streak. "
                    f"Last completed build #{finished[0].get('number')} had result: {finished[0].get('result')}.")
        streak_builds = []
        for b in finished:
            if b.get("result") == "FAILURE": streak_builds.append(b)
            else: break
        first = streak_builds[-1]
        return (f"Job '{job}' has been failing since build #{first.get('number','?')}.\n"
                f"  First failure in streak: #{first.get('number','?')} on {_format_ts(first.get('timestamp'))}\n"
                f"  Consecutive failure count: {len(streak_builds)}\n"
                f"  URL: {first.get('url','')}")

    raise ValueError(f"Unsupported internal query tool: {tool_name}")


async def execute_internal_admin_tool(tool_name: str, tool_args: dict) -> str:
    tool_args = normalize_admin_tool_args(tool_name, tool_args)
    confirm   = to_bool(tool_args.get("confirm"))
    job       = tool_args.get("jobFullName")
    jobs      = tool_args.get("jobFullNames") or []
    bns       = tool_args.get("buildNumbers") or []

    if tool_name in DESTRUCTIVE_INTERNAL_TOOLS and not confirm:
        raise PermissionError("This is a destructive action and requires explicit confirmation.")

    if tool_name == "deleteJob":
        if not job: raise ValueError("jobFullName is required")
        try:
            await delete_job(job)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 403:
                raise PermissionError(f"Jenkins refused to delete job '{job}' (403 Forbidden). Check 'Delete' permission.") from e
            raise
        return f"Jenkins job '{job}' has been deleted successfully."

    if tool_name == "triggerJobBuild":
        if not job: raise ValueError("jobFullName is required")
        await trigger_job_build(job)
        return f"Build triggered for job '{job}'."

    if tool_name == "triggerJobsBuilds":
        if not jobs: raise ValueError("jobFullNames is required")
        return await trigger_jobs_builds(jobs)

    if tool_name == "deleteBuild":
        if not job: raise ValueError("jobFullName is required")
        selector = coerce_build_selector(tool_args.get("buildNumber"))
        try:
            await delete_build(job, tool_args.get("buildNumber"))
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 403:
                raise PermissionError(f"Jenkins refused to delete build '{selector}' of '{job}' (403 Forbidden).") from e
            raise
        return f"Jenkins build '{selector}' of job '{job}' deleted successfully."

    if tool_name == "abortBuild":
        if not job: raise ValueError("jobFullName is required")
        selector = coerce_build_selector(tool_args.get("buildNumber"))
        try:
            await abort_build(job, tool_args.get("buildNumber"))
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 403:
                raise PermissionError(f"Jenkins refused to abort build '{selector}' of '{job}' (403 Forbidden).") from e
            raise
        return f"Abort requested for build '{selector}' of job '{job}'."

    if tool_name == "disableJob":
        if not job: raise ValueError("jobFullName is required")
        await disable_job(job); return f"Jenkins job '{job}' has been disabled."

    if tool_name == "enableJob":
        if not job: raise ValueError("jobFullName is required")
        await enable_job(job); return f"Jenkins job '{job}' has been re-enabled."

    if tool_name == "wipeJobWorkspace":
        if not job: raise ValueError("jobFullName is required")
        await wipe_job_workspace(job); return f"Workspace for '{job}' has been wiped."

    if tool_name == "deleteJobs":
        if not jobs: raise ValueError("jobFullNames is required")
        results = []; ok = 0
        for j in jobs:
            try:
                await delete_job(j); ok += 1; results.append(f"[OK] Deleted '{j}'")
            except Exception as e:
                logger.warning(f"Deleting job '{j}' failed: {e}")
                results.append(f"[FAILED] '{j}': {e}")
        return finalize_bulk_result(f"Deleted {ok}/{len(jobs)} job(s).", results, ok=ok)

    if tool_name == "disableJobs":
        if not jobs: raise ValueError("jobFullNames is required")
        results = []; ok = 0
        for j in jobs:
            try:
                await disable_job(j); ok += 1; results.append(f"[OK] Disabled '{j}'")
            except Exception as e:
                logger.warning(f"Disabling job '{j}' failed: {e}")
                results.append(f"[FAILED] '{j}': {e}")
        return finalize_bulk_result(f"Disabled {ok}/{len(jobs)} job(s).", results, ok=ok)

    if tool_name == "enableJobs":
        if not jobs: raise ValueError("jobFullNames is required")
        results = []; ok = 0
        for j in jobs:
            try:
                await enable_job(j); ok += 1; results.append(f"[OK] Enabled '{j}'")
            except Exception as e:
                logger.warning(f"Enabling job '{j}' failed: {e}")
                results.append(f"[FAILED] '{j}': {e}")
        return finalize_bulk_result(f"Enabled {ok}/{len(jobs)} job(s).", results, ok=ok)

    if tool_name == "wipeJobWorkspaces":
        if not jobs: raise ValueError("jobFullNames is required")
        results = []; ok = 0
        for j in jobs:
            try:
                await wipe_job_workspace(j); ok += 1; results.append(f"[OK] Wiped workspace of '{j}'")
            except Exception as e:
                logger.warning(f"Wiping workspace of job '{j}' failed: {e}")
                results.append(f"[FAILED] '{j}': {e}")
        return finalize_bulk_result(f"Wiped workspace for {ok}/{len(jobs)} job(s).", results, ok=ok)

    if tool_name == "deleteBuilds":
        if not job: raise ValueError("jobFullName is required")
        if not bns:  raise ValueError("buildNumbers is required")
        results = []; ok = 0
        for build in bns:
            selector = coerce_build_selector(build)
            try:
                await delete_build(job, build); ok += 1
                results.append(f"[OK] Deleted build '{selector}' of '{job}'")
            except httpx.HTTPStatusError as e:
                logger.warning(f"Deleting build '{selector}' of '{job}' failed: {describe_http_error(e)}")
                if e.response.status_code == 403:
                    results.append(f"[DENIED] Build '{selector}' — 403 Forbidden. Check 'Delete' permission.")
                else:
                    results.append(f"[FAILED] Build '{selector}': HTTP {e.response.status_code}")
            except Exception as e:
                logger.warning(f"Deleting build '{selector}' of '{job}' failed: {e}")
                results.append(f"[FAILED] Build '{selector}': {e}")
        summary = f"Deleted {ok}/{len(bns)} build(s) for job '{job}'."
        if ok == 0 and any("DENIED" in r for r in results):
            summary = "All delete requests were denied by Jenkins (403 Forbidden). Check user permissions."
        return finalize_bulk_result(summary, results, ok=ok)

    if tool_name == "abortBuilds":
        if not job: raise ValueError("jobFullName is required")
        if not bns:  raise ValueError("buildNumbers is required")
        results = []; ok = 0
        for build in bns:
            selector = coerce_build_selector(build)
            try:
                await abort_build(job, build); ok += 1
                results.append(f"[OK] Aborted build '{selector}' of '{job}'")
            except httpx.HTTPStatusError as e:
                logger.warning(f"Aborting build '{selector}' of '{job}' failed: {describe_http_error(e)}")
                if e.response.status_code == 403:
                    results.append(f"[DENIED] Build '{selector}' — 403 Forbidden. Check 'Cancel' permission.")
                else:
                    results.append(f"[FAILED] Build '{selector}': HTTP {e.response.status_code}")
            except Exception as e:
                logger.warning(f"Aborting build '{selector}' of '{job}' failed: {e}")
                results.append(f"[FAILED] Build '{selector}': {e}")
        summary = f"Abort requested for {ok}/{len(bns)} build(s) of job '{job}'."
        if ok == 0 and any("DENIED" in r for r in results):
            summary = "All abort requests were denied by Jenkins (403 Forbidden)."
        return finalize_bulk_result(summary, results, ok=ok)

    raise ValueError(f"Unsupported internal admin tool: {tool_name}")


# ============================================================
# FIX RESPONSE BUILDER
# ============================================================

async def build_fix_response(
    *,
    user_input: str,
    tool_name: str,
    tool_args: dict,
    jenkins_output: str,
    provider_resolved: str,
) -> ChatResponse:
    job = tool_args.get("jobFullName")
    if not job:
        return ChatResponse(
            reply="Please provide the exact Jenkins job name so I can inspect the script and build output.",
            proposed_fix=None, action=None, provider=provider_resolved,
        )

    current_script_type = None
    current_script      = None
    script_error        = ""
    try:
        config_xml = await get_job_config_xml(job)
        current_script_type, current_script = extract_job_script_and_type(config_xml)
        logger.info(f"Extracted script for job={job}, type={current_script_type}")
    except ConfigurationError:
        raise
    except httpx.HTTPStatusError as e:
        script_error = describe_http_error(e)
        logger.warning(f"Could not fetch config.xml of '{job}': {script_error}")
    except (ValueError, ET.ParseError, httpx.HTTPError) as e:
        script_error = str(e)
        logger.warning(f"Could not extract Jenkins script of '{job}': {script_error}")

    if not current_script:
        return ChatResponse(
            reply=(
                f"I analyzed the build output but could not retrieve the pipeline script of '{job}' "
                f"from config.xml ({script_error or 'no script found'}). "
                f"Here is what the log shows:\n\n{extract_error_excerpt(jenkins_output)}"
            ),
            proposed_fix=None, action=None, provider=provider_resolved,
        )

    system_content = f"""
You are a senior DevOps / Jenkins expert.
Analyze the build failure and return a JSON object that fixes it.

REQUIRED JSON SCHEMA:
{{
  "reply": "<concise explanation of what went wrong and what you fixed>",
  "proposed_fix": {{
    "job_name": "{job}",
    "script_type": "{current_script_type or 'groovy'}",
    "old_script": "<EXACT original script from config.xml, verbatim>",
    "new_script": "<FIXED script — MUST differ from old_script>",
    "explanation": "<one sentence: what was wrong and what you changed>",
    "detected_issues": ["<issue 1>"],
    "root_cause": "<exact root cause>",
    "analysis": "<brief technical analysis>"
  }}
}}

CRITICAL RULES:
1. old_script MUST be copied VERBATIM from the "Current Jenkins script" section below.
2. new_script MUST be DIFFERENT from old_script — find and fix the bug.
3. Cross-reference the build log error with the script.
4. Do NOT include log lines or stack traces inside old_script or new_script.
5. Keep JSON valid and fully escaped (\\n for newlines inside strings).
6. If the script cannot be fixed, set proposed_fix to null and explain in "reply".
"""

    processed_output = extract_error_excerpt(jenkins_output, max_lines=160)
    final_user_content = (
        f"User request: {user_input}\n\n"
        f"=== Build log (from {tool_name}) ===\n{processed_output}\n\n"
        f"=== Current Jenkins script (type={current_script_type}) ===\n{current_script}\n\n"
        "STEP 1 — Find the EXACT failing command in the build log error.\n"
        "STEP 2 — Find that command in the script above.\n"
        "STEP 3 — Copy the FULL original script verbatim into old_script.\n"
        "STEP 4 — Fix ONLY the buggy line(s) in new_script.\n"
        "STEP 5 — Verify new_script differs from old_script."
    )

    final_content = await llm_chat(
        [{"role": "system", "content": system_content},
         {"role": "user",   "content": final_user_content}],
        temperature=0.1,
        num_ctx=8192,
        num_thread=OLLAMA_NUM_THREAD,
        provider=provider_resolved,
        response_format="json_object",
        max_response_tokens=4096,
    )

    logger.info(f"Fix JSON from model: {final_content}")
    final_content = strip_markdown_fences(final_content).strip()

    try:
        obj        = parse_model_json(final_content)
        reply_text = str(obj.get("reply", "") or "").strip()
        pf         = obj.get("proposed_fix")

        if not reply_text:
            reply_text = extract_error_excerpt(jenkins_output) or f"Tool '{tool_name}' executed."

        # Retry if proposed_fix is incomplete
        if pf is not None and not is_complete_fix_payload(pf):
            old_n = sanitize_script_text(pf.get("old_script", ""))
            new_n = sanitize_script_text(pf.get("new_script", ""))
            if old_n == new_n and old_n:
                reason = "old_script and new_script are IDENTICAL — you did not fix anything. Re-read the error and change new_script."
            else:
                missing = [k for k in ["job_name","script_type","old_script","new_script","explanation"] if not pf.get(k)]
                reason  = f"Missing required fields: {', '.join(missing)}." if missing else "proposed_fix is incomplete."

            logger.warning(f"Incomplete proposed_fix: {reason} — retrying.")
            repair_content = await llm_chat(
                [{"role": "system", "content": system_content + f"\n\n=== REPAIR MODE ===\nPrevious answer rejected: {reason}\nReturn corrected JSON now."},
                 {"role": "user",   "content": final_user_content}],
                temperature=0.05,
                num_ctx=8192,
                num_thread=OLLAMA_NUM_THREAD,
                provider=provider_resolved,
                response_format="json_object",
                max_response_tokens=4096,
            )
            try:
                obj2 = parse_model_json(strip_markdown_fences(repair_content).strip())
                reply_text = obj2.get("reply", reply_text)
                pf         = obj2.get("proposed_fix")
            except (ValueError, TypeError) as repair_err:
                logger.warning(f"Repair-mode response was unusable, keeping the first answer: {repair_err}")

        proposed_fix = None
        if pf and isinstance(pf, dict):
            old_c = sanitize_script_text(pf.get("old_script", ""))
            new_c = sanitize_script_text(pf.get("new_script", ""))
            if (pf.get("job_name") and old_c and new_c and old_c != new_c
                    and pf.get("explanation")
                    and not contains_console_log_markers(old_c)
                    and not contains_console_log_markers(new_c)):
                proposed_fix = ProposedFix(
                    job_name     = str(pf.get("job_name") or job),
                    script_type  = str(pf.get("script_type") or current_script_type or "groovy"),  # type: ignore
                    old_script   = old_c,
                    new_script   = new_c,
                    explanation  = str(pf.get("explanation")),
                    detected_issues = pf.get("detected_issues"),
                    root_cause      = pf.get("root_cause"),
                    analysis        = pf.get("analysis"),
                )

        return ChatResponse(reply=reply_text, proposed_fix=proposed_fix,
                            action=None, provider=provider_resolved, tool_used=tool_name)

    except (ValueError, TypeError, KeyError) as json_err:
        logger.error(f"Error parsing fix JSON: {json_err}\n{traceback.format_exc()}")
        return ChatResponse(
            reply=(
                "I found the Jenkins issue but the model response could not be parsed "
                f"({json_err}). Here is the build output I analyzed:\n\n"
                f"{extract_error_excerpt(jenkins_output)}"
            ),
            proposed_fix=None, action=None, provider=provider_resolved,
        )


# ============================================================
# DYNAMIC AGENT CORE
# ============================================================

async def build_unified_catalog() -> Tuple[Dict[str, Dict[str, Any]], str]:
    """
    Fetch the live MCP server catalog and merge with internal REST-backed tools.
    Fully dynamic: adding/removing tools in the MCP server plugin is reflected
    automatically after the cache TTL expires. No code change needed.

    Returns (catalog, warning); `warning` is non-empty when the MCP catalog could
    not be loaded and only internal tools are available.
    """
    warning, _, mcp_schema_map = await get_mcp_tools_inventory_cached()
    unified: Dict[str, Dict[str, Any]] = dict(mcp_schema_map)
    for name, spec in INTERNAL_TOOL_SCHEMAS.items():
        unified[name] = spec
    logger.info(f"[Catalog] {len(mcp_schema_map)} MCP + {len(INTERNAL_TOOL_SCHEMAS)} internal = {len(unified)} total tools")
    return unified, warning


def render_catalog_for_llm(tool_schema_map: Dict[str, Dict[str, Any]]) -> str:
    """
    Render the full tool catalog as a structured string for the LLM system prompt.
    Compact but complete: name, description, and all parameters with types and requirement.
    """
    blocks = []
    for name, spec in tool_schema_map.items():
        desc   = (spec.get("description") or "").replace("\n", " ").strip()
        if len(desc) > 220:
            desc = desc[:217] + "..."
        schema = spec.get("inputSchema") or {}
        props  = schema.get("properties") or {}
        req    = schema.get("required") or []

        if props:
            param_lines = []
            for pname, pspec in props.items():
                ptype  = pspec.get("type", "any")
                if isinstance(ptype, list):
                    ptype = "|".join(str(t) for t in ptype)
                pdesc  = (pspec.get("description") or "")[:100]
                marker = "[req]" if pname in req else "[opt]"
                param_lines.append(f"  {pname} ({ptype}) {marker}: {pdesc}")
            params_str = "\n".join(param_lines)
        else:
            params_str = "  (no parameters)"

        blocks.append(f"[{name}]\n{desc}\n{params_str}")

    return "\n\n".join(blocks)


async def llm_select_tool_dynamic(
    user_input: str,
    tool_schema_map: Dict[str, Dict[str, Any]],
    provider: str,
) -> Tuple[Optional[str], bool, Optional[str]]:
    """
    Phase 1 — Tool selection.
    The LLM receives the FULL live tool catalog (fetched from MCP server at runtime)
    and picks the single best tool for the user's request.
    Returns: (tool_name | None, requires_confirmation, direct_reply | None)
    """
    catalog_str = render_catalog_for_llm(tool_schema_map)
    tool_count  = len(tool_schema_map)

    system_prompt = f"""You are a Jenkins AI assistant routing agent.
You have access to {tool_count} live Jenkins tools listed below.

{'='*60}
FULL TOOL CATALOG ({tool_count} tools):
{'='*60}
{catalog_str}
{'='*60}

YOUR TASK:
Analyze the user's request and select the single most appropriate tool.

SELECTION RULES:
1. tool_name MUST be an EXACT name from the catalog above. NEVER invent, abbreviate, or guess names.
2. Set tool_name to null ONLY if:
   a) The request is purely conceptual with zero need for live Jenkins data, OR
   b) A required parameter (like jobFullName) is completely absent — then ask in direct_reply.
3. requires_confirmation = true ONLY for tools whose names contain "delete", "wipe", or "abort".
4. If the user explicitly names a tool (e.g. "use comparePipelineRuns"), always use that exact tool if it exists in the catalog.
5. viewName defaults to "All" when the user asks about all jobs/views without specifying one.
6. For "compare build X and Y" → comparePipelineRuns.
7. For "stage duration/timing" → getPipelineStageTimings.
8. For "failing jobs" → getFailingJobsSummary.
9. For "job config summary/configuration" → getJobConfigSummary.
10. For "analyze/root cause/why did it fail" → analyzePipelineFailure.
11. For "deployment history" → getDeploymentHistory.
12. For "fix/repair the pipeline/script" → getBuildLog or getReplayScripts (to read the script before proposing a fix).

Return ONLY this JSON — no markdown, no explanation:
{{
  "tool_name": "<exact name from catalog, or null>",
  "requires_confirmation": false,
  "direct_reply": null
}}

When tool_name is null, put your answer or clarification question in direct_reply."""

    raw = await llm_chat(
        [{"role": "system", "content": system_prompt},
         {"role": "user",   "content": sanitize_user_input(user_input)}],
        temperature=0.0,
        num_ctx=10000,
        num_thread=OLLAMA_NUM_THREAD,
        provider=provider,
        response_format="json_object",
        max_response_tokens=128,
    )

    logger.info(f"[Phase-1] LLM raw: {raw}")
    raw = strip_markdown_fences(raw).strip()

    try:
        obj           = parse_model_json(raw)
        raw_tool      = obj.get("tool_name")
        direct_reply  = obj.get("direct_reply")
        requires_conf = bool(obj.get("requires_confirmation", False))

        tool_name: Optional[str] = None
        if raw_tool and str(raw_tool).strip().lower() not in ("null", "none", ""):
            candidate = str(raw_tool).strip()
            if candidate in tool_schema_map:
                tool_name = candidate
            else:
                logger.warning(f"[Phase-1] Hallucinated tool '{candidate}' — not in catalog, ignored.")
                direct_reply = direct_reply or (
                    f"I tried to use tool '{candidate}' but it doesn't exist in the current Jenkins MCP catalog. "
                    "Please rephrase your request or check the available tools."
                )

        # Auto-enforce confirmation for destructive tools
        if tool_name and any(kw in tool_name.lower() for kw in ("delete", "wipe", "abort")):
            requires_conf = True

        return tool_name, requires_conf, direct_reply

    except (ValueError, TypeError, AttributeError) as exc:
        logger.error(f"[Phase-1] JSON parse failed: {exc}\n{traceback.format_exc()}")
        return None, False, (
            "I could not interpret the tool-selection response from the model "
            f"({exc}). Please rephrase your request or retry."
        )


async def llm_extract_args_dynamic(
    user_input: str,
    tool_name: str,
    tool_spec: Dict[str, Any],
    provider: str,
) -> dict:
    """
    Phase 2 — Argument extraction.
    The LLM receives ONLY the schema of the selected tool and extracts the arguments
    the user mentioned. Focused single-tool prompt = minimal hallucination.
    """
    schema = tool_spec.get("inputSchema") or {}
    props  = schema.get("properties") or {}
    req    = schema.get("required") or []

    if not props:
        return {}

    schema_str = json.dumps(schema, ensure_ascii=False, indent=2)

    system_prompt = f"""Extract the arguments for the Jenkins tool "{tool_name}" from the user's request.

Tool description: {tool_spec.get("description", "")}

Exact parameter schema:
{schema_str}

Required parameters: {json.dumps(req)}

EXTRACTION RULES:
1. Only use parameter names that exist in the schema above. Never add extra keys.
2. Only include values the user explicitly mentioned.
3. buildNumber → include ONLY if the user gave a specific number. Use -1 for tools that require it when user says "last build". Omit entirely if user didn't specify.
4. viewName → use "All" as default when the user asks globally without naming a view.
5. lastN / maxResults / scanLast / logLines → use a sensible default (10–20, 50 for log lines) if not specified by the user.
6. jobFullName → strip quotes, extract only the raw job name/path.
7. parameterName → use empty string "" if the user didn't mention one.
8. Remove parameters with null or empty string values unless they are required.

Return ONLY this JSON:
{{"arguments": {{...}}}}"""

    raw = await llm_chat(
        [{"role": "system", "content": system_prompt},
         {"role": "user",   "content": sanitize_user_input(user_input)}],
        temperature=0.0,
        num_ctx=2048,
        num_thread=OLLAMA_NUM_THREAD,
        provider=provider,
        response_format="json_object",
        max_response_tokens=256,
    )

    logger.info(f"[Phase-2] raw args for '{tool_name}': {raw}")
    raw = strip_markdown_fences(raw).strip()

    try:
        obj  = parse_model_json(raw)
        args = obj.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}

        # Remove nulls
        args = {k: v for k, v in args.items() if v is not None}

        # Normalize job name
        if "jobFullName" in args and args["jobFullName"]:
            args["jobFullName"] = clean_job_name(str(args["jobFullName"]))

        logger.info(f"[Phase-2] normalized args: {args}")
        return args

    except (ValueError, TypeError, AttributeError) as exc:
        logger.error(f"[Phase-2] JSON parse failed for '{tool_name}': {exc}\n{traceback.format_exc()}")
        if req:
            raise UpstreamServiceError(
                f"The model returned unusable arguments for tool '{tool_name}' ({exc}); "
                f"required parameters are {', '.join(req)}."
            ) from exc
        return {}


async def execute_any_tool(tool_name: str, tool_args: dict) -> str:
    """
    Generic tool executor.
    Routes to the correct backend without any hardcoded tool-name checks in business logic:
      - tool_name in INTERNAL_TOOL_SCHEMAS → local REST implementation
      - anything else                       → MCP server call (dynamic)
    """
    if tool_name in INTERNAL_TOOL_SCHEMAS:
        if tool_name in INTERNAL_QUERY_TOOLS:
            return await execute_internal_query_tool(tool_name, tool_args)
        else:
            return await execute_internal_admin_tool(tool_name, tool_args)
    else:
        return await call_mcp_tool_safe(tool_name, tool_args)


async def synthesize_reply(
    user_input: str,
    tool_name: str,
    tool_output: str,
    provider: str,
) -> str:
    """Produce a concise human-readable reply from raw tool output."""
    processed = truncate_text(tool_output, 8000)
    hint      = render_tool_output_hint(tool_name, processed)

    content = await llm_chat(
        [
            {"role": "system", "content": (
                f"You are a senior DevOps assistant. "
                f"You just called the Jenkins tool '{tool_name}' and received its live output. "
                "Write a concise, human-readable answer based ONLY on that output. "
                "Never invent data, build numbers, job names, or log content. "
                "Never output raw JSON. "
                "If the output is empty or inconclusive, say so clearly."
            )},
            {"role": "user", "content": (
                f"User request: {user_input}\n\n"
                f"Tool: {tool_name}\n\n"
                f"Raw output:\n{processed}\n\n"
                f"Readable rendering:\n{hint}"
            )},
        ],
        temperature=0.2,
        num_ctx=4096,
        num_thread=OLLAMA_NUM_THREAD,
        provider=provider,
        response_format="text",
        max_response_tokens=1024,
    )

    result = strip_markdown_fences(content).strip()
    return result or hint or processed or f"Tool '{tool_name}' completed successfully."


def _is_fix_request(user_input: str) -> bool:
    lower = sanitize_user_input(user_input).lower()
    return bool(re.search(
        r"\b(fix|repair|patch|correct|propose[\s_-]?fix|update[\s\w]*pipeline|broken[\s\w]*pipeline)\b",
        lower,
    ))


def _is_catalog_query(user_input: str) -> bool:
    lower = sanitize_user_input(user_input).lower()
    return bool(re.search(
        r"\b(what tools?|list tools?|show tools?|available tools?|what can you do|mcp tools?|which tools?)\b",
        lower,
    ))


# ============================================================
# MAIN AGENT
# ============================================================

async def get_agent_response(user_input: str, provider: str = "auto") -> ChatResponse:
    """
    Fully dynamic Jenkins AI agent.

    Flow:
      1. Fetch live unified tool catalog (MCP server + internal tools, cached).
      2. Phase-1 LLM call: pick the best tool from the LIVE catalog.
      3. Phase-2 LLM call: extract arguments from the selected tool's schema.
      4. Confirmation gate for destructive tools.
      5. Execute tool via generic executor.
      6. Synthesize a human-readable reply.

    No hardcoded tool names in routing logic.
    Adding/removing tools in the MCP server plugin = zero code changes needed.
    """
    auth_header = os.getenv("JENKINS_AUTH")
    if not auth_header:
        raise ConfigurationError(
            "JENKINS_AUTH environment variable is not set — the backend cannot talk to Jenkins."
        )

    user_input      = sanitize_user_input(user_input)
    provider_solved = resolve_provider(provider)

    if not user_input.strip():
        return ChatResponse(reply="Please enter a Jenkins question.",
                            proposed_fix=None, action=None, provider=provider_solved)

    try:
        # ── 1. Live unified catalog ──────────────────────────────────────────
        unified_catalog, catalog_warning = await build_unified_catalog()

        # ── Fast path: user is asking what tools are available ───────────────
        if _is_catalog_query(user_input):
            lines = [f"Here are the {len(unified_catalog)} Jenkins tools I can use:\n"]
            if catalog_warning:
                lines.append(f"Note — only internal tools are available right now: {catalog_warning}\n")
            mcp_tools      = [(n, s) for n, s in unified_catalog.items() if n not in INTERNAL_TOOL_SCHEMAS]
            internal_tools = [(n, s) for n, s in unified_catalog.items() if n in INTERNAL_TOOL_SCHEMAS]
            if mcp_tools:
                lines.append("**MCP server tools:**")
                for name, spec in mcp_tools:
                    desc = (spec.get("description") or "")[:100].replace("\n", " ")
                    lines.append(f"- **{name}** — {desc}")
            if internal_tools:
                lines.append("\n**Internal tools (REST):**")
                for name, spec in internal_tools:
                    desc = (spec.get("description") or "")[:100].replace("\n", " ")
                    lines.append(f"- **{name}** — {desc}")
            lines.append("\nAsk me to use any of them by name or describe what you need.")
            return ChatResponse(reply="\n".join(lines),
                                proposed_fix=None, action=None, provider=provider_solved)

        # ── 2. Phase-1: LLM selects tool from live catalog ───────────────────
        tool_name, requires_conf, direct_reply = await llm_select_tool_dynamic(
            user_input=user_input,
            tool_schema_map=unified_catalog,
            provider=provider_solved,
        )
        logger.info(f"[Agent] Phase-1 → tool={tool_name}, confirm={requires_conf}")

        # ── 3. No tool needed ────────────────────────────────────────────────
        if not tool_name:
            if direct_reply:
                return ChatResponse(reply=direct_reply,
                                    proposed_fix=None, action=None, provider=provider_solved)
            # LLM returned neither tool nor reply → general knowledge fallback
            fallback = await llm_chat(
                [
                    {"role": "system", "content": (
                        "You are a senior Jenkins DevOps assistant. "
                        "Answer from general Jenkins/DevOps knowledge. "
                        "Do NOT invent live Jenkins data (job names, build results, logs). "
                        "If you need the user to provide a job name or build number, ask clearly."
                    )},
                    {"role": "user", "content": user_input},
                ],
                temperature=0.3,
                num_ctx=4096,
                num_thread=OLLAMA_NUM_THREAD,
                provider=provider_solved,
                response_format="text",
                max_response_tokens=1024,
            )
            return ChatResponse(reply=strip_markdown_fences(fallback).strip(),
                                proposed_fix=None, action=None, provider=provider_solved)

        # ── 4. Phase-2: LLM extracts arguments ──────────────────────────────
        tool_spec = unified_catalog[tool_name]
        if catalog_warning:
            logger.warning(f"[Agent] Running with a degraded tool catalog: {catalog_warning}")
        tool_args = await llm_extract_args_dynamic(
            user_input=user_input,
            tool_name=tool_name,
            tool_spec=tool_spec,
            provider=provider_solved,
        )
        logger.info(f"[Agent] Phase-2 → args={tool_args}")

        # ── 5. Confirmation gate (destructive tools) ─────────────────────────
        if requires_conf and not contains_explicit_confirmation(user_input):
            reply_text, action_meta = build_confirmation_reply(tool_name, tool_args)
            return ChatResponse(reply=reply_text, proposed_fix=None,
                                action=action_meta, provider=provider_solved)
        if requires_conf and tool_name in INTERNAL_TOOL_SCHEMAS:
            tool_args["confirm"] = True

        # ── 6. Execute tool ──────────────────────────────────────────────────
        logger.info(f"[Agent] Executing {tool_name}({tool_args})")
        jenkins_output = await execute_any_tool(tool_name, tool_args)

        # ── 7. Fix/repair flow ───────────────────────────────────────────────
        if _is_fix_request(user_input):
            return await build_fix_response(
                user_input=user_input,
                tool_name=tool_name,
                tool_args=tool_args,
                jenkins_output=jenkins_output,
                provider_resolved=provider_solved,
            )

        # ── 8. Synthesize human reply ────────────────────────────────────────
        reply_text  = await synthesize_reply(user_input, tool_name, jenkins_output, provider_solved)
        action_meta = build_mcp_tool_action_meta(tool_name, tool_args, status="success")

        return ChatResponse(
            reply=reply_text,
            proposed_fix=None,
            action=action_meta,
            provider=provider_solved,
            tool_used=tool_name,
        )

    except PermissionError as e:
        # Jenkins refused the action: this is an answer for the user, not a server failure.
        logger.warning(f"[Agent] Permission error: {e}")
        return ChatResponse(reply=str(e), proposed_fix=None, action=None, provider=provider_solved)


# ============================================================
# CATALOG ENDPOINT HELPERS
# ============================================================

def build_tools_catalog_response(
    mcp_schema_map: Dict[str, Dict[str, Any]],
    warning: str = "",
) -> ToolsCatalogResponse:
    """Build the /mcp-tools API response. Grouped into MCP tools and internal tools."""
    all_tools: List[ToolListItem] = []
    for name, spec in mcp_schema_map.items():
        is_internal = name in INTERNAL_TOOL_SCHEMAS
        all_tools.append(ToolListItem(
            name=name,
            description=spec.get("description", ""),
            arguments=spec.get("inputSchema", {}),
            internal=is_internal,
        ))

    mcp_items      = [t for t in all_tools if not t.internal]
    internal_items = [t for t in all_tools if t.internal]

    groups = []
    if mcp_items:
        groups.append(ToolGroup(title="MCP server tools", tools=mcp_items[:TOOLS_CATALOG_MAX_ITEMS_PER_GROUP]))
    if internal_items:
        groups.append(ToolGroup(title="Internal tools", tools=internal_items))

    source = "live_mcp" if mcp_items else "internal_only"
    return ToolsCatalogResponse(
        source=source,
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        tool_count=len(all_tools),
        groups=groups,
        raw_tools=all_tools,
        warning=warning or None,
    )


# ============================================================
# FASTAPI APP
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    provider = resolve_provider(None)
    if provider == "ollama":
        logger.info(f"Startup: warming up Ollama model '{MODEL_NAME}' (num_gpu={OLLAMA_NUM_GPU})...")
        try:
            async with httpx.AsyncClient() as http_client:
                await http_client.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model":      MODEL_NAME,
                        "prompt":     "",
                        "keep_alive": -1,
                        "options": {
                            "num_gpu":    OLLAMA_NUM_GPU,
                            "num_keep":   OLLAMA_NUM_KEEP,
                            "num_thread": OLLAMA_NUM_THREAD,
                        },
                    },
                    timeout=None,
                )
            logger.info(f"Model '{MODEL_NAME}' warmed up. ✅")
        except Exception as e:
            logger.warning(f"Model warm-up failed: {e}")

    # Pre-warm MCP catalog cache
    try:
        await get_mcp_tools_inventory_cached()
        logger.info("MCP catalog cache pre-warmed. ✅")
    except Exception as e:
        logger.warning(f"MCP cache pre-warm failed: {e}")

    yield


app = FastAPI(title="ST Jenkins AI Assistant", version="4.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.exception_handler(ConfigurationError)
async def handle_configuration_error(request: Request, exc: ConfigurationError):
    logger.error(f"Configuration error on {request.url.path}: {exc}")
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(UpstreamServiceError)
async def handle_upstream_error(request: Request, exc: UpstreamServiceError):
    logger.error(f"Upstream failure on {request.url.path}: {exc}")
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(PermissionError)
async def handle_permission_error(request: Request, exc: PermissionError):
    logger.warning(f"Permission denied on {request.url.path}: {exc}")
    return JSONResponse(status_code=403, content={"detail": str(exc)})


@app.exception_handler(httpx.HTTPStatusError)
async def handle_httpx_status_error(request: Request, exc: httpx.HTTPStatusError):
    detail = describe_http_error(exc)
    logger.error(f"Upstream HTTP error on {request.url.path}: {detail}")
    status = 404 if exc.response.status_code == 404 else 502
    return JSONResponse(status_code=status, content={"detail": f"Jenkins request failed — {detail}"})


@app.exception_handler(httpx.HTTPError)
async def handle_httpx_transport_error(request: Request, exc: httpx.HTTPError):
    logger.error(f"Upstream transport error on {request.url.path}: {exc}")
    return JSONResponse(status_code=502, content={"detail": f"Could not reach Jenkins: {exc}"})


# ============================================================
# API ENDPOINTS
# ============================================================

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "4.0",
        "provider_default": DEFAULT_LLM_PROVIDER,
        "ollama_model": MODEL_NAME,
        "gpu_config": {
            "num_gpu":    OLLAMA_NUM_GPU,
            "num_thread": OLLAMA_NUM_THREAD,
            "num_keep":   OLLAMA_NUM_KEEP,
        },
        "stchatgpt_persona":          STCHATGPT_PERSONA,
        "stchatgpt_client_app_name":  STCHATGPT_CLIENT_APP_NAME,
        "stchatgpt_base_url":         STCHATGPT_BASE_URL,
        "stchatgpt_runtime_configured": bool(load_stchatgpt_runtime_config().get("api_key")),
        "stchatgpt_runtime_file":     str(STCHATGPT_RUNTIME_FILE),
        "mcp_url":                    JENKINS_MCP_URL,
        "mcp_cache_ttl_seconds":      MCP_TOOLS_CACHE_TTL_SECONDS,
        "supported_providers":        ["auto", "ollama", "openai", "stchatgpt"],
        "routing": "dynamic — tool selection driven by live MCP catalog injected into LLM system prompt",
    }


@app.get("/stchatgpt-config", response_model=STChatGPTConfigResponse)
async def get_stchatgpt_config():
    cfg = load_stchatgpt_runtime_config()
    return {
        "configured":       bool(cfg.get("api_key")),
        "api_key_masked":   _mask_api_key(cfg.get("api_key")),
        "base_url":         cfg.get("base_url", STCHATGPT_BASE_URL),
        "client_app_name":  cfg.get("client_app_name", STCHATGPT_CLIENT_APP_NAME),
        "persona":          cfg.get("persona", STCHATGPT_PERSONA),
        "remote_user":      cfg.get("remote_user", STCHATGPT_REMOTE_USER),
        "reasoning_effort": cfg.get("reasoning_effort", STCHATGPT_REASONING_EFFORT or "none"),
        "file_path":        str(STCHATGPT_RUNTIME_FILE),
    }


@app.post("/stchatgpt-config", response_model=STChatGPTConfigResponse)
async def save_stchatgpt_config(req: STChatGPTConfigRequest):
    try:
        req_data = req.model_dump() if hasattr(req, "model_dump") else req.dict()
        saved    = save_stchatgpt_runtime_config(req_data)
        if not saved.get("api_key"):
            raise HTTPException(status_code=400, detail="API key is required the first time.")
        return {
            "configured":       True,
            "api_key_masked":   _mask_api_key(saved.get("api_key")),
            "base_url":         saved.get("base_url", STCHATGPT_BASE_URL),
            "client_app_name":  saved.get("client_app_name", STCHATGPT_CLIENT_APP_NAME),
            "persona":          saved.get("persona", STCHATGPT_PERSONA),
            "remote_user":      saved.get("remote_user", STCHATGPT_REMOTE_USER),
            "reasoning_effort": saved.get("reasoning_effort", STCHATGPT_REASONING_EFFORT or "none"),
            "file_path":        str(STCHATGPT_RUNTIME_FILE),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to save ST ChatGPT config: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Failed to save ST ChatGPT configuration: {e}")


@app.get("/mcp-tools", response_model=ToolsCatalogResponse)
async def get_mcp_tools_catalog():
    """Returns the live tool catalog as seen by the LLM (MCP server tools + internal tools)."""
    try:
        unified, warning = await build_unified_catalog()
    except (ConfigurationError, UpstreamServiceError, httpx.HTTPError):
        raise
    except Exception as e:
        logger.error(f"Failed to build tools catalog: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Failed to load MCP tools catalog: {e}")
    return build_tools_catalog_response(unified, warning)


@app.post("/mcp-tools/refresh")
async def refresh_mcp_tools_cache():
    """Force a refresh of the MCP tools cache (useful after adding/removing tools in Jenkins)."""
    await invalidate_mcp_tools_cache()
    try:
        unified, warning = await build_unified_catalog()
    except (ConfigurationError, UpstreamServiceError, httpx.HTTPError):
        raise
    except Exception as e:
        logger.error(f"Failed to refresh tools catalog: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Failed to refresh MCP tools cache: {e}")
    return {
        "status":     "degraded" if warning else "ok",
        "tool_count": len(unified),
        "mcp_count":  len(unified) - len(INTERNAL_TOOL_SCHEMAS),
        "internal_count": len(INTERNAL_TOOL_SCHEMAS),
        "warning":    warning or None,
        "message":    warning or "MCP tools cache refreshed successfully.",
    }


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        return await get_agent_response(request.message, request.provider)
    except (HTTPException, ConfigurationError, UpstreamServiceError, PermissionError, httpx.HTTPError):
        raise
    except ValueError as e:
        logger.warning(f"Invalid chat request: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unhandled error in chat_endpoint: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Unexpected server error: {e}")


@app.post("/apply-fix", response_model=ApplyFixResponse)
async def apply_fix_endpoint(req: ApplyFixRequest):
    try:
        logger.info(f"Apply-fix: job={req.job_name}, type={req.script_type}, auto_trigger={req.auto_trigger}")
        config_xml = await get_job_config_xml(req.job_name)

        if req.script_type == "groovy":
            current_script = extract_inline_pipeline_script(config_xml)
            proposed_new   = sanitize_script_text(req.new_script)
            if looks_like_full_groovy_pipeline(proposed_new):
                final_script = proposed_new
            else:
                if not req.old_script:
                    raise HTTPException(status_code=400, detail=(
                        "For Groovy pipeline patching, old_script is required when new_script is only a snippet."
                    ))
                final_script = patch_inline_groovy_script(current_script, req.old_script, req.new_script)
            new_config_xml = update_pipeline_script_in_config(config_xml, final_script)
        else:
            new_command    = sanitize_script_text(req.new_script)
            new_config_xml = update_freestyle_shell_in_config(config_xml, new_command)

        await update_job_config_xml(req.job_name, new_config_xml)

        if req.auto_trigger:
            await trigger_job_build(req.job_name)
            message = "Script updated and a new build has been triggered."
        else:
            message = "Script updated. No build triggered (auto_trigger=false)."

        logger.info(f"Apply-fix succeeded for job={req.job_name}")
        return ApplyFixResponse(status="ok", message=message)

    except (HTTPException, ConfigurationError, PermissionError, httpx.HTTPError):
        raise
    except (ValueError, ET.ParseError) as e:
        logger.warning(f"Apply-fix rejected for job={req.job_name}: {e}")
        raise HTTPException(status_code=400, detail=f"Apply-fix rejected: {e}")
    except Exception as e:
        logger.error(f"Error in apply_fix_endpoint: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Apply-fix failed: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)