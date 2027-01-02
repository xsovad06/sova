"""SOVA: an autonomous AI development crew.

Allowed imports: none (the package root only resolves its version lazily).
"""

from typing import Any

__all__ = ["__version__"]


def __getattr__(name: str) -> Any:
    """Resolve ``sova.__version__`` lazily (PEP 562).

    An eager import of ``sova.utils.version`` would make every ``import sova`` load structlog, rich and pygments (about
    65 ms), and any future ``import sova`` inside that subtree a circular import.
    """
    if name == "__version__":
        from sova.utils.version import get_version

        return get_version()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
