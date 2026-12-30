# FastAPI and Async Python: Mistakes Reviews Keep Finding

Every rule here comes from repeated review findings, not from general advice. A rule the project wrote itself wins over one below. Where a rule below narrows a general guideline, installed or not, the rule below wins.

## Async Code

- **Never block the event loop.** One blocking call stops every other request. These all block: reading a file, loading the configuration, a synchronous database driver, the system keyring, a host name lookup, `subprocess.run`, `time.sleep`, and the first import of a large package. Move the call off the loop:

  ```python
  config = await asyncio.to_thread(load_config, project_dir)
  ```

  This holds for small configuration reads as well, even where a general performance guideline allows those inline: a loader may open a database when its cache is empty. FastAPI runs a plain `def` dependency in a thread, so turning it into `async def` moves its blocking calls onto the loop.
- **A timeout around `to_thread` stops the waiting, not the thread.** The thread keeps running and keeps its place in the pool, so repeated calls fill the pool. Set the limit inside the function (a connect or read timeout), or keep one call in flight and let later callers wait for it.
- **`except Exception` does not catch a cancellation.** `asyncio.CancelledError` is a `BaseException`. Undo or record state in `finally`, or in `except BaseException` followed by `raise`. An `await` in that cleanup can be cancelled again, so shield it and keep a reference to the task:

  ```python
  _cleanups: set[asyncio.Task] = set()  # module level: the event loop holds tasks only weakly

  undo = asyncio.create_task(restore(run_id))
  _cleanups.add(undo)
  undo.add_done_callback(_cleanups.discard)
  await asyncio.shield(undo)
  ```

  Catch errors of the cleanup itself, or they replace the cancellation.
- **Another request can run at every `await`.** Checking first and writing later lets two through. Claim the work in one statement and look at the row count:

  ```python
  claimed = await session.execute(update(Job).where(Job.id == job_id, Job.status == "pending").values(status="running"))
  if claimed.rowcount == 0:
      raise JobTakenError(job_id)
  ```

  Inside one process, record the claim before the first `await`. Do not read a counter or a JSON column, change it and write it back whole. Add in SQL, and remember that `NULL + 1` is `NULL`.

## Routes

- **Every known failure of a route gets its own status.** An exception nobody mapped is a 500 without a reason. Go through what the service, the configuration and the database can raise. An exception in a `Depends` is raised before the handler's `try`, so map it in the dependency or in an exception handler of the app.
- **Do not map a whole exception class to one 4xx.** `except ValueError` that answers 400 also hides bugs. Raise a class of your own for the case the client caused, and keep a failure of the server a 5xx.
- **Stored data can have the wrong shape.** Valid JSON may be a list or `null`, a key may be missing, and a column may be `NULL`. Check before `.get()`, `.lower()` or a sort.
- **Authenticate before any dependency that can fail**, so a request without credentials gets 401 and not 500.
- **List every error status in the route's `responses=`**, the ones a helper raises included:

  ```python
  @router.post("/jobs/{job_id}/stop", responses={404: {"description": "No such job"}, 409: {"description": "Not running"}})
  ```

## Errors and Logs

- **Know what an `except` misses:**

  | You catch | It misses |
  |---|---|
  | `OSError` around reading text | `UnicodeDecodeError`, which is a `ValueError` |
  | `httpx.HTTPError` | `httpx.InvalidURL` |
  | `ValueError` around `json.loads` | `RecursionError` on deeply nested input, which is a `RuntimeError` |
  | `ProcessLookupError` around `os.kill` | `PermissionError`, when the process id was reused |
  | A non-zero exit code | `FileNotFoundError`, when the program is not installed |

- **Keep secrets out of tracebacks and error text.** Where a token, a header or the configuration is in reach, log `type(exc).__name__` without `exc_info`, even where a general guideline asks for `exc_info=True`:
  - some traceback renderers print local variables;
  - a pydantic `ValidationError` prints the rejected value;
  - `httpx` logs the full request URL at INFO, the secret part of a webhook URL included;
  - a database URL can carry its password in the query string too.

  Never return raw exception text to the client.

## Migrations

- **Test the upgrade and the downgrade with rows in the tables.** An empty database hides lost rows and values that no longer fit.
- **On SQLite, Alembic's batch mode copies the table and drops the old one.** With foreign keys enforced, that drop also deletes rows that point at it with `ON DELETE CASCADE`. Turn enforcement off before the migration's transaction starts.
- **SQLite accepts what PostgreSQL rejects**, such as text longer than `VARCHAR(50)`. Validate the length in the model, or run the test on PostgreSQL.
- **Name every constraint.** A later migration cannot drop one without a name.
- **Do not fill old rows with the current time** when the code reads that column as the time something happened.

## Tests

- **A test must fail when the code is broken.** Check the value, not only that a key exists, a mock was called or nothing was raised. `not in` and `all()` pass on an empty result, so check first that something is there. Never take the expected value from the constant or function under test.
- **No real clock.** Pass a fixed time in. A test that builds "today" from the real time fails around midnight UTC.
- **No `sleep` before an assertion, and no upper limit on elapsed time.** Both fail on a busy machine. Wait for an event or for the task itself.
- **Reset module-level state.** Caches, "already warned" sets and defaults that creating the app sets survive into the next test. Reset them in a fixture that always runs.
- **Never touch the developer's real files.** Point `HOME` and the configuration paths at `tmp_path`. A subprocess inherits the real environment unless you pass one.
