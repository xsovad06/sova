"""Optional Headroom-based prompt compression.

Without the ``headroom-ai`` package, or with ``compression.enabled`` off (the default), ``compress()`` is an identity
passthrough. Live calls reach it through ``sova.llm.client.maybe_compress()``.
"""

from __future__ import annotations

from sova.config.loader import load_config
from sova.utils.logging import get_logger

try:
    from headroom import compression as headroom_compression  # optional extra (headroom-ai)

    _HEADROOM_AVAILABLE = True
except ImportError:
    _HEADROOM_AVAILABLE = False
    headroom_compression = None

log = get_logger()

# Content-type hints Headroom accepts as strategy values. Unknown content types
# fall back to the "text" strategy rather than raising.
_KNOWN_STRATEGIES = frozenset({"text", "json", "code", "log", "diff"})
_DEFAULT_STRATEGY = "text"


def compress(text: str, content_type: str = "text", cwd: str | None = None) -> str:
    """Compress ``text`` via Headroom when enabled, available, and large enough (``min_chars``).

    Returns the input unchanged otherwise, and when Headroom raises: compression must never break a caller.
    *content_type* is "text", "json", "code", "log" or "diff"; an unknown one counts as "text". *cwd* is where config is
    resolved from.
    """
    if not _HEADROOM_AVAILABLE:
        return text

    cfg = load_config(project_dir=cwd)
    if not cfg.compression.enabled:
        return text

    before_chars = len(text)
    if before_chars < cfg.compression.min_chars:
        return text

    strategy = content_type if content_type in _KNOWN_STRATEGIES else _DEFAULT_STRATEGY

    try:
        result = headroom_compression.compress(text, content_type=strategy)
        compressed = result.compressed
    except Exception as exc:  # noqa: BLE001 (Headroom surfaces arbitrary errors; any failure returns the original text)
        log.warning("compression.failed", content_type=content_type, error=str(exc), exc_info=True)
        return text

    after_chars = len(compressed)
    log.info(
        "compression.applied",
        content_type=content_type,
        before_chars=before_chars,
        after_chars=after_chars,
        compression_ratio=after_chars / before_chars if before_chars else 1.0,
    )
    return compressed
