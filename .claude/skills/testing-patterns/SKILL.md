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
- `tests/conftest.py` holds only truly cross-suite fixtures: the autouse isolation fixtures (`_isolate_sova_env` strips ambient `SOVA_*` env vars), `reset_db_rows`, `dashboard_app` and `seed_config` (seeds DB-backed `project_settings` instead of writing `sova.toml`, matching production config storage). Use `seed_config(project_dir, **values)` for any test that needs configured values, don't write a `sova.toml` file.
- Tests grouped with classes. Beyond the shared fixtures above, fixtures are defined per-file, not shared.

## Before Adding a Test

- One test per behavior: add a test only for something no existing test already proves
- A case that differs from an existing test only in inputs and expected result becomes a case of that test (parametrize it if it is not yet), not a new function
- No test whose only assertion is that a mock was called, unless that call is the contract (the side effect is what the code exists to produce)
- No test asserting that a phrase exists in documentation or other prose, unless another component parses that phrase; no test asserting only that an attribute or import exists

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
   patch.object(sova.runs.pool, "_get_project_agents", return_value=pa)  # not a facade that re-exports it
   ```

3. **ShellResult factory**: define per-file:
   ```python
   def _shell_result(stdout="", stderr="", returncode=0):
       return ShellResult(returncode=returncode, stdout=stdout, stderr=stderr)
   ```

4. **Context factory**: define per-file:
   ```python
   def _make_ctx(**kwargs) -> ExecutionContext:
       defaults = {
           "project_dir": Path("/tmp/test"),
           "config": ProjectConfig(),
           "adapter": _mock_adapter(),
           "issue_number": "42",
           "role": "developer",
       }
       defaults.update(kwargs)
       return ExecutionContext(**defaults)
   ```

5. **Multi-call methods**: use `side_effect` list.

## Pitfalls

- **Clear caches**: file-backed services (handoff, log) cache by mtime. Clear `_handoff_caches` in tests.
- **Session pattern**: always `async with await get_session() as session:`.
- **DB fixture**: request `reset_db_rows`; never add a `scope="module"` DB fixture.
- **Don't add new shared fixtures to `tests/conftest.py`** beyond the ones listed above: copy per-file helpers instead, unless the fixture is genuinely needed suite-wide.
- **A new module-level cache or lock dict needs an autouse clear fixture in the same PR**: any `_cache: dict` or `_locks: dict[..., asyncio.Lock]` added to `sova/` gets an autouse fixture that `.clear()`s it before and after each test. An `asyncio.Lock` is bound to the event loop that first used it, so a stale one leaks across tests and can bypass active patches.
- **A regression or concurrency test must fail with the fix reverted**: before trusting it, revert the fix locally and watch it fail. A `gather()` test whose mocks never suspend (no `await asyncio.sleep(0)` or `asyncio.Event` barrier) runs sequentially and proves nothing about concurrency.
- **Module-level cache requires `setup_method` in ALL test classes**: when a service function has a module-level cache, add `setup_method: clear_cache()` to every test class in the file that calls it, not just new ones. Cache type changes (`tuple|None` -> `dict`) require updating all reset patterns (`= None` -> `.clear()`).
- **Direct unit tests for mocked functions**: if a function is always mocked in integration tests, SonarCloud flags 0% coverage. Add a dedicated test class with direct calls to cover the implementation paths (e.g. `TestIsIssue` alongside code that always mocks `_is_issue()`).
- **Cover except blocks explicitly for the SonarCloud gate**: swallowed-error handlers (`except (OSError, Exception)`) add uncovered lines that can fail the `new_coverage` threshold (80%) even on a small diff. Add a test with `side_effect=OSError(...)` (or the specific exception) that triggers each except path; for file I/O, `patch.object(Path, "read_text"/"write_text", side_effect=OSError(...))` covers read and write failures independently.
- **`MagicMock(name="foo")` sets repr, not `.name`**: `name=` is a reserved constructor arg. Assign after construction: `mock = MagicMock(); mock.name = "foo"`.
- **Spawn mock functions must use `**kwargs`**: `async def _capture_spawn(prompt, cwd, **kwargs)` absorbs new parameters without breaking when `spawn()` gains kwargs.
- **`TaskRun` uses `started_at`, not `created_at`**: most ORM models use `created_at`, but `TaskRun` uses `started_at`/`ended_at`. Referencing `TaskRun.created_at` raises `AttributeError` silently swallowed by broad `except Exception`.

## Running

- `make check` before push (close to CI, not identical: see docs/testing-guidelines.md)
- `make test-py` for pytest only
- `make lint` for ShellCheck + Ruff

## Negative Control

For a test written after the code it covers: break the covered line with a change that keeps the module importable, run the test, and confirm it fails on an assertion for the expected behavior, not with a syntax, import, or collection error. Restore the line, and confirm with `git diff` that the mutation is gone. A test that stays green with the line broken does not cover it.
