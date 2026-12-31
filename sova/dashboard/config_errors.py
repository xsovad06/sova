"""One HTTP answer for a project config that cannot be loaded, shared by every route that needs it.

The mapping is by cause, so the same failure reads the same on every endpoint:

- a config that fails validation is a 422 naming the first fields (``Invalid configuration: ...``);
- an old config file that could not be imported (``LegacyConfigError``) is a 400 when the file or its values are at
  fault and a 503 when the database is; both details name the file and ``sova doctor``, which says what is wrong;
- a missing or unparsable value (``FileNotFoundError``, ``ValueError``, ``KeyError``) is a 400 with a fixed detail, a
  problem with the project the operator can fix;
- any other expected failure (``OSError``, ``SQLAlchemyError``: a database or I/O failure) is a 503 with a fixed
  detail.

Every one of these is logged before it is translated, with its traceback except for a ``LegacyConfigError``, whose
reason says it all without a frame that could hold the file's values. None of their text is returned. An exception
outside that list (an ``AttributeError`` or ``TypeError`` from a bug in the loader) is not caught here: it reaches the
catch-all handler in ``create_app()``, which answers a 500 and logs it as unexpected.

``ValidationError`` subclasses ``ValueError`` in Pydantic v2, so the validation branch must stay ahead of the
``ValueError`` one: an empty ``errors()`` list still answers 422, never the 400 for an unparsable file.
"""

from __future__ import annotations

from collections.abc import Callable

from fastapi import HTTPException
from pydantic import ValidationError

from sova.config.db_loader import CONFIG_LOAD_ERRORS
from sova.config.legacy_toml import LegacyConfigError
from sova.config.models import ProjectConfig
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.config_errors")


def validation_detail(exc: Exception) -> str | None:
    """A readable message for a Pydantic ``ValidationError`` (or an error caused by one), else None."""
    cause = exc if isinstance(exc, ValidationError) else exc.__cause__
    if not isinstance(cause, ValidationError):
        return None
    fields = [f"{'.'.join(str(p) for p in err.get('loc', []))}: {err.get('msg', '')}" for err in cause.errors()]
    return f"Invalid configuration: {'; '.join(fields[:3])}" if fields else None


def legacy_import_detail(exc: LegacyConfigError) -> str:
    """What a client is told about a failed import: the file's name, never its path or the reason."""
    return f"Could not import {exc.path.name} into the settings database; run sova doctor"


def config_http_error(exc: Exception, *, event: str) -> HTTPException:
    """The ``HTTPException`` for a config load failure *exc*, after logging it under *event*."""
    if isinstance(exc, LegacyConfigError):
        log.warning(event, path=str(exc.path), reason=exc.reason)
        return HTTPException(status_code=503 if exc.unavailable else 400, detail=legacy_import_detail(exc))
    log.warning(event, exc_info=True)
    if isinstance(exc, ValidationError) or isinstance(exc.__cause__, ValidationError):
        return HTTPException(status_code=422, detail=validation_detail(exc) or "Invalid configuration")
    if isinstance(exc, FileNotFoundError | ValueError | KeyError):
        return HTTPException(status_code=400, detail="Failed to load project config")
    return HTTPException(status_code=503, detail="Failed to load configuration")


def load_config_or_http(loader: Callable[[], ProjectConfig], *, event: str) -> ProjectConfig:
    """Run *loader* (a no-argument config load), turning a failure into ``config_http_error()``."""
    try:
        return loader()
    except CONFIG_LOAD_ERRORS as exc:
        raise config_http_error(exc, event=event) from exc
    except RuntimeError as exc:
        # load_config() wraps a config that fails validation in one; any other RuntimeError is a bug.
        if not isinstance(exc.__cause__, ValidationError):
            raise
        raise config_http_error(exc, event=event) from exc
