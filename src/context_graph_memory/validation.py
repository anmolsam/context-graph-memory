"""Normalization shared by storage, traversal and time-dependent reads."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone

Time = str | datetime


def text(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    if re.search(r"[\x00\ud800-\udfff]", value):
        raise ValueError(f"invalid character in {field}")
    return value.strip()


def positive_id(value: int, field: str) -> int:
    if type(value) is not int or not 0 < value < 2**63:
        raise ValueError(f"{field} must be a positive integer id")
    return value


def confidence(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("confidence must be a number between 0 and 1")
    return float(value) or 0.0


def timestamp(value: Time | None = None) -> str:
    """Return comparable UTC timestamps, including on Python 3.10."""
    if value is None:
        value = datetime.now(timezone.utc)
    try:
        if isinstance(value, str):
            if value.endswith("Z"):
                value = value[:-1] + "+00:00"
            value = datetime.fromisoformat(value)
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return (
            value.astimezone(timezone.utc)
            .isoformat(timespec="microseconds")
            .replace("+00:00", "Z")
        )
    except (AttributeError, OverflowError, ValueError) as exc:
        raise ValueError("expected an ISO 8601 date or timestamp") from exc


def age_days(start: str, end: str) -> float:
    start_at = datetime.fromisoformat(start.removesuffix("Z"))
    end_at = datetime.fromisoformat(end.removesuffix("Z"))
    return max(0.0, (end_at - start_at).total_seconds() / 86400)


def canonical(value: object) -> str:
    try:
        encoded = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
        )
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("expected a JSON value with finite numbers") from exc
    if re.search(r"[\ud800-\udfff]", encoded):
        raise ValueError("invalid Unicode character in JSON")
    return encoded


def digest(*content: object) -> str:
    return hashlib.sha256(canonical(content).encode("utf-8")).hexdigest()
