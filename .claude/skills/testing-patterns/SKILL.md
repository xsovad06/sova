---
name: testing-patterns
description: SOVA test conventions (pytest async patterns, mock strategies, fixture patterns, dashboard ASGI testing). Auto-activates when writing or modifying test files in the tests/ directory.
allowed_tools: Read, Grep, Glob, Bash, Edit, Write
---

# SOVA Testing Patterns

When writing or modifying files in `tests/`, follow these conventions. Reference: `docs/testing-guidelines.md`.

## Framework

- `asyncio_mode = "auto"`: no `@pytest.mark.asyncio` needed on async tests
- Most tests are flat in `tests/`; a few isolated areas (e.g. `tests/runtime/`) get their own subdirectory with a local `conftest.py` when their fixtures don't apply elsewhere
- `tests/conftest.py` holds the fixtures several files share, among them the autouse isolation fixtures (`_isolate_sova_env` strips ambient `SOVA_*` env vars), `reset_db_rows`, `dashboard_app` and `seed_config` (seeds DB-backed `project_settings` instead of writing `sova.toml`, matching production config storage). Use `seed_config(project_dir, **values)` for any test that needs configured values, don't write a `sova.toml` file.
- Tests grouped with classes. A fixture several files use goes in `tests/conftest.py`; a non-fixture helper they share goes in a helper module (`tests/core_helpers.py`, `tests/process_fakes.py`, `tests/dashboard_helpers.py`) and is imported. One a single file uses stays in that file, and none is copied.

## Before Adding a Test

- List the scenarios the change must handle (success, failure, edge case) before writing a test: each gets one test, or one case of a parametrized test, and only when no existing test already proves it
- Scenarios that share a set-up, several failures of the same call, and a test that differs only in its values from an existing test or from another one you are writing are cases of one `pytest.mark.parametrize` test (a `pytest.param(..., id="...")` per case when the values do not name it; parametrize the existing test if it is not yet), never a function each
- When the change removes or replaces behavior, remove the tests of the old behavior in the same change: delete them, or turn them into the tests of the new behavior instead of adding a second set. Never delete a test only to make a failing check pass
- Do not write a test whose only assertion is that a mock was called: assert the result. When the call is the contract (a write, a send, a spawn the code exists to produce), assert what it was called with (`assert_called_once_with`), so the test fails when the code skips the side effect
- No test asserting that a phrase exists in documentation or other prose, unless another component parses that phrase; no test asserting only that an attribute or import exists
- New tests import at the top of the file; import inside a test only when the test needs the import to happen there, and say why in a comment

## Required Fixtures

### Shared in-memory DB (any file touching the ORM, or emitting feed events):
```python
pytestmark = pytest.mark.usefixtures("reset_db_rows")
```
One engine per xdist worker, emptied before each test. Never build a per-test engine with `init_db()`/`close_db()`, and never write `SOVA_DATABASE_URL` through `os.environ` (`tests/conftest.py` fails the module).

### Dashboard client (one app per module):
```python
@pytest.fixture
async def client(dashboard_app):
    async with AsyncClient(transport=ASGITransport(app=dashboard_app), base_url="http://test") as ac:
        yield ac
```
Call `create_app()` yourself only for an app built differently (build-time env or config, an explicit `project_dir`, multi-project mode).

## Mock Rules

1. **Patch at the import site**, not the definition site:
   ```python
   # Correct
   patch("sova.adapters.github.run", new_callable=AsyncMock)
   # Wrong
   patch("sova.utils.shell.run", new_callable=AsyncMock)
   ```
   Exception: when the code under test imports inside the function body (`from x import y` in the function), there is no module-level binding to patch, so patch the source module (`x.y`). Leave a one-line comment at the patch site so a reviewer does not "fix" it back.

1b. **Environment variables**: always `monkeypatch.setenv`/`delenv`, never assign to or pop from `os.environ` directly. A direct mutation outlives a failing test and leaks into every later test in the process.

2. **Use `patch.object` for split modules**: patch the actual submodule, not the re-export facade:
   ```python
   patch.object(sova.runs.pool, "get_project_agents", return_value=pa)  # not a facade that re-exports it
   ```

3. **ShellResult factory**: a file that builds several results keeps one (move it to a helper module once a second file needs it):
   ```python
   def _shell_result(stdout="", stderr="", returncode=0):
       return ShellResult(returncode=returncode, stdout=stdout, stderr=stderr)
   ```

4. **Context factory**: import `_make_ctx` from `tests/core_helpers.py` and pass the test's `tmp_path` (`_make_ctx(tmp_path, issue_number="7")`), never a literal `/tmp/...` path. Define a local factory only when a file needs other defaults.

5. **Multi-call methods**: use `side_effect` list.

## Pitfalls

- **Clear caches**: file-backed services (handoff, log) cache by mtime. Clear `_handoff_caches` in tests.
- **Session pattern**: always `async with await get_session() as session:`.
- **DB fixture**: request `reset_db_rows`; never add a `scope="module"` DB fixture.
- **`tests/conftest.py` takes no fixture or helper that only one file uses**: keep it in that file.
- **A new module-level cache or lock dict needs an autouse clear fixture in the same PR**: any `_cache: dict` or `_locks: dict[..., asyncio.Lock]` added to `sova/` gets an autouse fixture that `.clear()`s it before and after each test. An `asyncio.Lock` is bound to the event loop that first used it, so a stale one leaks across tests and can bypass active patches.
- **A regression or concurrency test must fail with the fix reverted**: before trusting it, revert the fix locally and watch it fail. A `gather()` test whose mocks never suspend (no `await asyncio.sleep(0)` or `asyncio.Event` barrier) runs sequentially and proves nothing about concurrency.
- **Module-level cache requires `setup_method` in ALL test classes**: when a service function has a module-level cache, add `setup_method: clear_cache()` to every test class in the file that calls it, not just new ones. Cache type changes (`tuple|None` -> `dict`) require updating all reset patterns (`= None` -> `.clear()`).
- **Meeting the coverage gates**: SonarCloud requires 80% of a PR's new lines covered, and `make check` 94% of the whole tree. A function every test mocks and a swallowed-error handler (`except OSError`) count as uncovered. When a change is below a gate, add cases to the test that already sets up the uncovered path; write a new test function only when none has that set-up. The mocked function gets direct tests of its behavior, not one per branch; the failures of one call are one parametrized test with a `side_effect` per case (for file I/O, `patch.object(Path, "read_text", side_effect=OSError(...))`), not a test per `except` path. Each case asserts the result, never only that a line ran.
- **`MagicMock(name="foo")` sets repr, not `.name`**: `name=` is a reserved constructor arg. Assign after construction: `mock = MagicMock(); mock.name = "foo"`.
- **Spawn mock functions must use `**kwargs`**: `async def _capture_spawn(prompt, cwd, **kwargs)` absorbs new parameters without breaking when `spawn()` gains kwargs.
- **`TaskRun` uses `started_at`, not `created_at`**: most ORM models use `created_at`, but `TaskRun` uses `started_at`/`ended_at`. Referencing `TaskRun.created_at` raises `AttributeError` silently swallowed by broad `except Exception`.
- **Never let a mocked `Path` reach `/`**: the result's `str()` becomes a real file named `<MagicMock ...>` once something creates it. Return real `tmp_path` entries instead.

## Running

- `make check` before push (close to CI, not identical: see docs/testing-guidelines.md)
- `make test-py` for pytest only
- `make lint` for ShellCheck + Ruff

## Negative Control

For a test written after the code it covers: break the covered line with a change that keeps the module importable, run the test, and confirm it fails on an assertion for the expected behavior, not with a syntax, import, or collection error. Restore the line, and confirm with `git diff` that the mutation is gone. A test that stays green with the line broken does not cover it.
