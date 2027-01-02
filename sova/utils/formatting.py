"""Text formatting and slug generation utilities for SOVA."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from decimal import Decimal

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[ -/]+[0-~]|[@-Z\\-_])")


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences (colors, cursor moves, OSC titles) from *text*."""
    return _ANSI_ESCAPE_RE.sub("", text)


def slugify(text: str, max_length: int = 50) -> str:
    """Convert text to a URL/branch-safe slug.

    Examples:
        slugify("Add user authentication") -> "add-user-authentication"
        slugify("Fix bug #42: NullPointer!") -> "fix-bug-42-nullpointer"
    """
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = text.strip("-")
    if len(text) > max_length:
        text = text[:max_length].rsplit("-", 1)[0]
    return text


def branch_name(issue_number: int | str, title: str, prefix: str = "feat") -> str:
    """Generate a conventional branch name from an issue.

    Examples:
        branch_name(42, "Add login page") -> "agent/feat/42-add-login-page"
    """
    slug = slugify(title, max_length=40)
    return f"agent/{prefix}/{issue_number}-{slug}"


def truncate(text: str, max_length: int = 200) -> str:
    """Truncate text with ellipsis."""
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def as_utc(dt: datetime) -> datetime:
    """An aware UTC datetime; a naive one is taken as UTC, the way the database stores every timestamp."""
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def iso_utc(dt: datetime | None) -> str | None:
    """Format a datetime as ISO 8601 with explicit UTC timezone.

    SQLite returns naive datetimes even when stored with timezone=True.
    Without the +00:00 suffix, browsers interpret ISO strings as local time.
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def decimal_to_json(value: Decimal | None) -> str:
    """Convert a Decimal to a JSON-safe string for API responses.

    Centralizes Decimal-to-string serialization at the API boundary
    so monetary values stay as Decimal throughout business logic.
    Returns a string representation to avoid float precision loss.
    """
    if value is None:
        return "0.00"
    return str(value)


def decimal_to_float(obj: object) -> object:
    """Convert every Decimal in *obj*, recursing through dicts, lists and tuples, to float for a JSON response.

    For display values (charts, projections) only: money that must survive exactly goes through :func:`decimal_to_json`
    or :func:`format_cost_usd`. A NaN or infinite Decimal becomes ``None``, since strict JSON has no such number.
    """
    if isinstance(obj, Decimal):
        return float(obj) if obj.is_finite() else None
    if isinstance(obj, dict):
        return {k: decimal_to_float(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [decimal_to_float(item) for item in obj]
    return obj


_COST_USD_QUANTUM = Decimal("0.000001")


def format_cost_usd(value: Decimal | float | int | None) -> str:
    """A cost as a string with the 6 decimals of a ``Numeric(10,6)`` column; NULL is "0.000000" too.

    Use it for every cost field, not ``decimal_to_json``, which writes NULL as "0.00".
    """
    decimal_value = value if isinstance(value, Decimal) else Decimal(str(value or 0))
    return decimal_to_json(decimal_value.quantize(_COST_USD_QUANTUM))


# An issue number ("42") or tracker key ("PROJ-123"): the shape the handoff files accept. It never starts with a
# hyphen, so a key can never be read as an option when an adapter passes it to a CLI. Anything else would reach the
# tracker as a lookup it cannot answer.
_ISSUE_KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,49}")


def normalize_issue_key(value: str | int) -> str:
    """*value* without surrounding space or a leading ``#``. Raises ``ValueError`` when it is no issue key."""
    cleaned = str(value).strip().lstrip("#")
    if not _ISSUE_KEY_RE.fullmatch(cleaned):
        raise ValueError("issue must be an issue number or key")
    return cleaned
