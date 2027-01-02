"""JSON parsing utilities for LLM responses, which wrap the JSON in code fences or in prose."""

from __future__ import annotations

import json

from sova.utils.markdown import strip_code_fences


def _from_first_bracket(inner: str) -> str:
    """Return *inner* from its first ``[`` or ``{`` (the JSON start), or all of it when it has neither."""
    for i, ch in enumerate(inner):
        if ch in ("[", "{"):
            return inner[i:].strip()
    return inner.strip()


def _first_object_with_key(text: str, key: str) -> dict | None:
    """Return the first JSON object in *text* that has *key*, else the first object decoded, else ``None``.

    An object nested in an earlier one is never returned on its own: ``{"review": {"findings": []}}`` yields the outer
    object. One inside a top-level array can match, even ahead of a later top-level object with the key.
    """
    decoder = json.JSONDecoder()
    first: dict | None = None
    pos = 0
    while (idx := text.find("{", pos)) >= 0:
        try:
            obj, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            if key in obj:
                return obj
            if first is None:
                first = obj
        pos = end
    return first


def _from_fences(cleaned: str) -> str | None:
    """Return the JSON inside the code fence of *cleaned*, or ``None`` when no fence decides it."""
    # A response wrapped in one fence goes through the canonical stripper, so triage and this function agree on every
    # wrapper shape. A fence left in the result means it was not the whole wrapper (prose follows it, or the content has
    # fences of its own), and the search below decides where the JSON is.
    if cleaned.startswith("```"):
        unwrapped = strip_code_fences(cleaned)
        if unwrapped and "```" not in unwrapped:
            return unwrapped if "\n" in cleaned else _from_first_bracket(unwrapped)

    # A fence in the middle of prose, or prose after the closing fence: find the first fenced block using
    # string ops (avoids ReDoS-prone regex). This is the one place a response is allowed to carry text
    # outside its fence, which strip_code_fences() deliberately does not tolerate.
    fence_start = cleaned.find("```")
    if fence_start == -1:
        return None
    fence_end = cleaned.find("\n", fence_start)
    if fence_end == -1:
        closing = cleaned.find("```", fence_start + 3)
        inner = cleaned[fence_start + 3 : closing] if closing != -1 else cleaned[fence_start + 3 :]
        return _from_first_bracket(inner)
    closing = cleaned.find("```", fence_end)
    if closing == -1:
        return None
    return cleaned[fence_end + 1 : closing].strip()


def _first_json_value(cleaned: str) -> str:
    """Return the first JSON value that decodes in unfenced *cleaned*, best effort, or ``""``.

    Tries ``raw_decode`` at each ``[`` or ``{`` so prose brackets (e.g. "[see docs]") are skipped;
    raw_decode handles brackets inside quoted strings, unlike manual bracket counting. When every
    attempt fails, returns the text from the last candidate bracket.
    """
    decoder = json.JSONDecoder()
    last_candidate = -1
    for i, ch in enumerate(cleaned):
        if ch not in ("[", "{"):
            continue
        try:
            obj, _end = decoder.raw_decode(cleaned, i)
        except json.JSONDecodeError:
            last_candidate = i
            continue
        return json.dumps(obj)
    return cleaned[last_candidate:] if last_candidate >= 0 else ""


def extract_json(text: str, *, prefer_key: str | None = None) -> str:
    """Extract JSON from LLM response, stripping markdown fences and prose; the result is a string, not parsed.

    With *prefer_key*, the first object anywhere in *text* that has that key wins (a response may echo an example before
    its real answer), else the first object that decodes, else the result without *prefer_key*.

    "" when the text has no ``{`` or ``[``. Brackets that do not decode come back as they are, so a caller wraps
    ``json.loads`` in a ``try`` and treats both as "no JSON".
    """
    cleaned = text.strip()
    if not cleaned:
        return ""

    if prefer_key is not None:
        preferred = _first_object_with_key(cleaned, prefer_key)
        if preferred is not None:
            return json.dumps(preferred)

    fenced = _from_fences(cleaned)
    if fenced is not None:
        return fenced
    return _first_json_value(cleaned)
