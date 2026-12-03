"""The dashboard's origin and CSRF wire contract, shared with the clients that call it.

The dashboard (``sova.dashboard.security``) checks every request against these names, and the MCP operator
client (``sova.mcp.operator``) sends them: the double-submit cookie and header, and how a ``--host`` value is
classified as loopback and written into an Origin string. Standard library only.
"""

from __future__ import annotations

import ipaddress

CSRF_COOKIE_NAME = "sova_csrf"
CSRF_HEADER_NAME = "x-csrf-token"

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def strip_brackets(host: str) -> str:
    """Unwrap an IPv6 literal written in URL form (`[::1]` -> `::1`)."""
    return host[1:-1] if host.startswith("[") and host.endswith("]") else host


def is_loopback_host(host: str) -> bool:
    """Return True when `host` names the loopback interface.

    Accepts every spelling a `--host` flag may carry: the literal names in
    `LOOPBACK_HOSTS`, any address in 127.0.0.0/8, and IPv6 loopback with or
    without URL brackets. A value that is neither `localhost` nor a parseable
    IP address is treated as non-loopback, which is the fail-closed direction.
    """
    bare = strip_brackets(host)
    if bare in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(bare).is_loopback
    except ValueError:
        return False


def format_host(host: str) -> str:
    """Bracket an IPv6 literal for use in an Origin string (`::1` -> `[::1]`).

    Already-bracketed input is normalized rather than double-bracketed.
    """
    bare = strip_brackets(host)
    return f"[{bare}]" if ":" in bare else bare
