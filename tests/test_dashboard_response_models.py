"""Ratchet on the dashboard routes that still answer without a named response schema.

See docs/api-contracts-guidelines.md, "Response Schemas".

Every new route declares a named response schema, and typing an old one lowers the ceiling in the same change, so the
count only goes down. A route counts as untyped when its response model is a bare or parametrized mapping
(``dict``, ``dict[str, Any]``, ``Mapping[...]``), a list of them (``list[dict]``), or when it declares no response
model at all (``response_model=None``, a raw ``JSONResponse``, no annotation) unless it answers a page, a redirect
or a stream, which has no JSON schema to publish.
"""

from __future__ import annotations

import collections.abc
import inspect
import types
import typing
from pathlib import Path

import pytest
from fastapi import routing
from starlette.responses import JSONResponse, Response

from sova.dashboard.app import create_app
from tests.conftest import restored_default_project

# #1385's metric is the routes whose ``response_model is dict`` (a bare ``-> dict`` annotation included): it counted
# 156, the first walk found 158 (two bare-dict routes merged between the count and the ratchet), and typing the Agents
# page routes took that to 143 and ``GET /agents/next-tasks`` to 142. It has its own ceiling, so the issue's number
# can only go down. Removing ``GET /quota/pr-queue`` took it to 141.
BARE_DICT_CEILING = 141
# The broader ratchet also counts parametrized mappings (18), lists of mappings and API routes with no response model:
# 185 when typing the Agents page routes began, 184 once ``GET /agents/next-tasks`` got ``NextTasksResponse``,
# 183 when ``GET /quota/pr-queue`` was removed.
UNTYPED_ROUTE_CEILING = 177

_MAPPING_ORIGINS = (dict, collections.abc.Mapping, collections.abc.MutableMapping)
# JSON-schema-less API prefixes: a ``-> Response`` route under them still counts, since it is an API answer.
_API_PREFIXES = ("/api/", "/a2a/")


def _is_mapping(model: object) -> bool:
    return model is dict or typing.get_origin(model) in _MAPPING_ORIGINS


# Response models that publish no shape: a bare list, ``Any`` and ``object`` say no more than ``dict`` does.
_SHAPELESS_MODELS: tuple[object, ...] = (list, typing.Any, object)


def _is_untyped_model(model: object) -> bool:
    """A bare or parametrized mapping, a list of them, a shapeless model, or a union holding one."""
    if _is_mapping(model) or any(model is shapeless for shapeless in _SHAPELESS_MODELS):
        return True
    origin = typing.get_origin(model)
    if origin in (list, collections.abc.Sequence):
        args = typing.get_args(model)
        return not args or any(_is_untyped_model(arg) for arg in args)
    if origin in (typing.Union, types.UnionType):
        return any(_is_untyped_model(arg) for arg in typing.get_args(model) if arg is not type(None))
    return False


def _return_annotation(endpoint: typing.Callable[..., object]) -> object:
    try:
        return typing.get_type_hints(endpoint).get("return", inspect.Signature.empty)
    except (NameError, TypeError):
        return inspect.signature(endpoint).return_annotation


def _answers_a_page_or_stream(path: str, endpoint: typing.Callable[..., object]) -> bool:
    """A route returning HTML, a redirect or a stream: a ``Response`` subclass other than ``JSONResponse``.

    A plain ``-> Response`` is a page only outside the API prefixes (the HTML pages return a ``TemplateResponse``).
    """
    annotation = _return_annotation(endpoint)
    if not (isinstance(annotation, type) and issubclass(annotation, Response)):
        return False
    if issubclass(annotation, JSONResponse):
        return False
    return annotation is not Response or not path.startswith(_API_PREFIXES)


def _api_routes(project_dir: Path) -> list[tuple[str, routing.APIRoute]]:
    with restored_default_project():
        app = create_app(project_dir=project_dir)
    return [
        (f"{','.join(sorted(context.methods or ()))} {context.path}", context.route)
        for context in routing.iter_route_contexts(app.routes)
        if isinstance(context.route, routing.APIRoute)
    ]


def _bare_dict_routes(project_dir: Path) -> list[str]:
    """The routes whose response model is exactly ``dict``: the metric #1385 started from."""
    return sorted(label for label, route in _api_routes(project_dir) if route.response_model is dict)


def _untyped_routes(project_dir: Path) -> list[str]:
    untyped = []
    for label, route in _api_routes(project_dir):
        path = label.split(" ", 1)[1]
        model = route.response_model
        if model is None:
            if _answers_a_page_or_stream(path, route.endpoint):
                continue
        elif not _is_untyped_model(model):
            continue
        untyped.append(label)
    return sorted(untyped)


def test_bare_dict_routes_only_go_down(tmp_path: Path) -> None:
    bare = _bare_dict_routes(tmp_path)
    assert bare, "found no bare-dict routes: the route walk no longer sees the API routers"
    assert len(bare) <= BARE_DICT_CEILING, (
        f"{len(bare)} routes answer with a bare dict, above the ceiling of {BARE_DICT_CEILING}: "
        "declare a named response schema on the new route"
    )
    assert len(bare) == BARE_DICT_CEILING, (
        f"only {len(bare)} routes answer with a bare dict now: lower BARE_DICT_CEILING to {len(bare)}"
    )


def test_untyped_routes_only_go_down(tmp_path: Path) -> None:
    untyped = _untyped_routes(tmp_path)
    assert untyped, "found no untyped routes: the route walk no longer sees the API routers"
    assert len(untyped) <= UNTYPED_ROUTE_CEILING, (
        f"{len(untyped)} routes answer without a named response schema, above the ceiling of "
        f"{UNTYPED_ROUTE_CEILING}: declare a named response schema on the new route"
    )
    assert len(untyped) == UNTYPED_ROUTE_CEILING, (
        f"only {len(untyped)} routes answer without a named schema now: lower UNTYPED_ROUTE_CEILING to {len(untyped)}"
    )


@pytest.mark.parametrize(
    ("model", "untyped"),
    [
        (dict, True),
        (dict[str, typing.Any], True),
        (dict[str, object], True),
        (collections.abc.Mapping[str, int], True),
        (list[dict], True),
        (list[dict[str, typing.Any]], True),
        (dict | None, True),
        (list, True),
        (typing.Any, True),
        (object, True),
        (list | None, True),
        (typing.Any | None, True),
        (list[list[dict]], True),
        (list[dict | int], True),
        (list[list[int]], False),
        (list[int], False),
        (int | None, False),
    ],
)
def test_a_mapping_in_any_form_counts_as_untyped(model: object, untyped: bool) -> None:
    assert _is_untyped_model(model) is untyped


def test_the_ratchet_leaves_no_default_project_behind(tmp_path: Path) -> None:
    from sova.runs import handoff_store
    from sova.runs import pool as agent_pool

    before = (agent_pool._default_project_dir, handoff_store._default_project_dir)
    projects_before = dict(agent_pool._projects)
    dirs_before = {slug: pa.project_dir for slug, pa in projects_before.items()}
    _untyped_routes(tmp_path)
    after = (agent_pool._default_project_dir, handoff_store._default_project_dir)
    assert after == before
    # The pool mapping is restored whole: the same objects under the same slugs, each with its own project dir.
    assert agent_pool._projects == projects_before
    assert all(agent_pool._projects[slug] is pa for slug, pa in projects_before.items())
    assert {slug: pa.project_dir for slug, pa in agent_pool._projects.items()} == dirs_before
