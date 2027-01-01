"""Read-only MCP over newline-delimited JSON-RPC 2.0."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, NoReturn, TextIO

from . import __version__
from .audit import DEFAULT_STALE_DAYS, audit
from .graph import DIRECTIONS, MAX_HOPS
from .pack import DEFAULT_BUDGET, DEFAULT_DECAY, DEFAULT_HOPS, build_pack
from .store import GraphStore

_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_TEXT = {"type": "string", "minLength": 1}
_AS_OF = {**_TEXT, "description": "ISO 8601 date or timestamp (default now)"}
_HOPS = {"type": "integer", "minimum": 0, "maximum": MAX_HOPS}
_DIRECTION = {
    **_TEXT,
    "enum": list(DIRECTIONS),
    "default": "both",
    "description": "Follow outgoing edges to targets, incoming edges to subjects, or both.",
}
_STRINGS = {"type": "array", "items": _TEXT}


def _tool(
    name: str, description: str, properties: dict[str, object], *required: str
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    }


_TOOLS = [
    _tool(
        "graph_query",
        "Read an entity neighborhood or search literal text. Provide key, search or both. "
        "Incoming or outgoing traversal requires a key.",
        {
            "key": {**_TEXT, "description": "Stable entity key"},
            "search": {**_TEXT, "description": "Case-insensitive substring"},
            "hops": {**_HOPS, "default": 1},
            "direction": _DIRECTION,
            "include_history": {"type": "boolean", "default": False},
            "as_of": _AS_OF,
        },
    ),
    _tool(
        "graph_pack",
        "Build a cited context pack from seed keys under a strict text token budget.",
        {
            "seeds": {**_STRINGS, "minItems": 1},
            "budget": {"type": "integer", "minimum": 0, "default": DEFAULT_BUDGET},
            "hops": {**_HOPS, "default": DEFAULT_HOPS},
            "direction": _DIRECTION,
            "decay": {
                "type": "number",
                "exclusiveMinimum": 0,
                "maximum": 1,
                "default": DEFAULT_DECAY,
            },
            "as_of": _AS_OF,
        },
        "seeds",
    ),
    _tool(
        "graph_audit",
        "Report contradictions, inconsistent history, stale links and orphans.",
        {
            "stale_days": {"type": "integer", "minimum": 0, "default": DEFAULT_STALE_DAYS},
            "functional_relations": _STRINGS,
            "as_of": _AS_OF,
        },
    ),
    _tool(
        "graph_stats",
        "Count graph records and report the database journal mode.",
        {"as_of": _AS_OF},
    ),
]
_TOOLS[0]["inputSchema"]["anyOf"] = [{"required": ["key"]}, {"required": ["search"]}]


class _RPCError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _matches(value: Any, schema: dict[str, Any]) -> bool:
    kind = schema["type"]
    if kind == "array":
        return (
            isinstance(value, list)
            and len(value) >= schema.get("minItems", 0)
            and all(_matches(item, schema["items"]) for item in value)
        )
    if kind == "string":
        return (
            isinstance(value, str)
            and len(value.strip()) >= schema["minLength"]
            and ("enum" not in schema or value in schema["enum"])
        )
    if kind == "boolean":
        return type(value) is bool
    if type(value) is not int and not (kind == "number" and type(value) is float):
        return False
    return bool(
        ("minimum" not in schema or value >= schema["minimum"])
        and ("exclusiveMinimum" not in schema or value > schema["exclusiveMinimum"])
        and ("maximum" not in schema or value <= schema["maximum"])
    )


def _call(store: GraphStore, name: object, args: object) -> object:
    tool = next((item for item in _TOOLS if item["name"] == name), None)
    if tool is None:
        raise _RPCError(-32602, "Unknown tool")
    schema = tool["inputSchema"]
    if not isinstance(args, dict) or not set(schema["required"]).issubset(args):
        raise _RPCError(-32602, "Invalid or missing tool arguments")
    if name == "graph_query" and not ({"key", "search"} & args.keys()):
        raise _RPCError(-32602, "Provide a key or search text")
    for key, value in args.items():
        prop = schema["properties"].get(key)
        if prop is None or not _matches(value, prop):
            raise _RPCError(-32602, f"Invalid argument: {key}")
    if name == "graph_query":
        return store.query(**args)
    if name == "graph_pack":
        return build_pack(store, **args).to_dict()
    if name == "graph_audit":
        return audit(store, **args)
    return store.stats(**args)


def _dispatch(store: GraphStore, method: str, params: dict[str, Any]) -> dict[str, object]:
    if method == "initialize":
        version = params.get("protocolVersion")
        return {
            "protocolVersion": version if version in _VERSIONS else _VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "context-graph-memory", "version": __version__},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": _TOOLS}
    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments", {})
        try:
            data = _call(store, name, args)
        except ValueError as exc:
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        return {"content": [{"type": "text", "text": json.dumps(data)}], "isError": False}
    raise _RPCError(-32601, "Method not found")


def _invalid_number(value: str) -> NoReturn:
    raise ValueError("Non-finite number")


def _response(store: GraphStore, line: str) -> dict[str, object] | None:
    request_id = None
    try:
        try:
            request = json.loads(line, parse_constant=_invalid_number)
        except (ValueError, RecursionError) as exc:
            raise _RPCError(-32700, "Parse error") from exc
        if (
            not isinstance(request, dict)
            or request.get("jsonrpc") != "2.0"
            or not isinstance(request.get("method"), str)
            or ("id" in request and type(request["id"]) not in (int, str))
        ):
            raise _RPCError(-32600, "Invalid Request")
        if "id" not in request:
            return None
        request_id = request["id"]
        params = request.get("params", {})
        if not isinstance(params, dict):
            raise _RPCError(-32602, "Invalid params")
        result = _dispatch(store, request["method"], params)
        return {"jsonrpc": "2.0", "id": request_id, "result": result}
    except _RPCError as exc:
        error = {"code": exc.code, "message": str(exc)}
    except (sqlite3.Error, UnicodeError, OverflowError):
        error = {"code": -32603, "message": "Internal error"}
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def serve(path: str | Path, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
    """Serve an existing database. Requests cannot select a database or change its mode."""
    reader = sys.stdin if stdin is None else stdin
    writer = sys.stdout if stdout is None else stdout
    with GraphStore(path, read_only=True) as store:
        for line in reader:
            response = _response(store, line)
            if response is not None:
                print(json.dumps(response), file=writer, flush=True)
