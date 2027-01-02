"""Shared detection of network-outage text in failure messages.

Leaf module: imports nothing from ``sova``, so the shell layer, the adapters, the dashboard services and the supervisor
can all use it without an import cycle.

It answers "does this text name a transport failure", never "did something fail". Network self-heal reads persisted
``TaskRun.error_message`` through it, so a false positive resumes a run that failed for another reason.
"""

from __future__ import annotations

import re

# Phrases only a DNS or transport failure produces. Every entry here was either
# observed verbatim in a real outage (see the table in the module tests) or is a
# standard resolver/socket string with no non-network meaning.
_UNAMBIGUOUS_PATTERNS: tuple[str, ...] = (
    "error connecting to api.github.com",
    "could not resolve host",
    "could not resolve hostname",
    "temporary failure in name resolution",
    "nodename nor servname provided",
    "name or service not known",
    "ssh: connect to host",
    "network is unreachable",
    "no route to host",
    "can't reach the api server",
    "cannot reach the api server",
)

# Node/libuv and getaddrinfo errno names, which the Claude CLI prints. With word boundaries: Python's own
# FileNotFoundError lowercases to a text that contains "enotfound", so a plain substring test would report a missing CLI
# binary as a network outage.
_ERRNO_RE = re.compile(r"\b(?:enotfound|eai_again|econnrefused|econnreset|etimedout|ehostunreach)\b")

# Phrases that unrelated local failures produce too (a lint step's "operation timed out", a test's "connection refused"
# against a local fixture). They count only when the same message also names a remote endpoint.
_AMBIGUOUS_PATTERNS: tuple[str, ...] = (
    "operation timed out",
    "connection timed out",
    "connection refused",
    "connection reset by peer",
    "failed to connect to",
    "could not read from remote repository",
    # Go's net/http text, which gh prints verbatim: 'Post "https://api.github.com/graphql": net/http: TLS
    # handshake timeout' (a reviewer run on 2026-11-26 lost its PR file list to one).
    "tls handshake timeout",
    # SOVA's own words for a check it could not complete ("GitHub was unreachable while checking PR #687"), read again
    # here to decide self-heal and address-cycle accounting. Not the bare "unreachable": next to a github.com URL in a
    # package path, a "code path unreachable" assertion would match, and a false positive both resumes a non-outage
    # failure and drops a real address cycle from the budget.
    "was unreachable while",
)

# Deliberately excludes a bare "http": it appears in unrelated prose and URLs
# throughout this codebase's error text. Each entry names a remote host or a
# transport endpoint specifically.
_REMOTE_CORROBORATORS: tuple[str, ...] = (
    "github",
    "anthropic",
    "githubstatus.com",
    "port 22",
    "port 443",
    "https://",
    "git@",
)


def looks_like_network_outage(text: str | None) -> bool:
    """Return True when ``text`` names a network/DNS transport failure.

    Missing, empty, or unmatched input returns False: the question is "does
    this name an outage", so an unrecognized failure is never assumed to be
    one. Ambiguous phrases require a remote endpoint in the same message.
    """
    if not text:
        return False

    # The Claude CLI emits Unicode punctuation ("Can't reach the API server —
    # check your internet or DNS"), so a curly apostrophe must match the same
    # pattern a straight one does.
    lower = text.lower().replace("’", "'")

    if any(pattern in lower for pattern in _UNAMBIGUOUS_PATTERNS):
        return True

    if _ERRNO_RE.search(lower):
        return True

    if any(pattern in lower for pattern in _AMBIGUOUS_PATTERNS):
        return any(corroborator in lower for corroborator in _REMOTE_CORROBORATORS)

    return False
