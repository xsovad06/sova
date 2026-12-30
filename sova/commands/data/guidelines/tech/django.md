# Django: Mistakes Reviews Keep Finding

Every rule here comes from repeated review findings, not from general advice. A rule of the project itself wins over one below.

## Queries

- **Put all conditions on one related row in one `filter()`.** Chained calls may match different rows:

  ```python
  # Matches a group with one member called "ann" and another member that is a bot
  Group.objects.filter(members__name="ann").filter(members__kind="bot")
  # Matches a group whose member "ann" is a bot
  Group.objects.filter(members__name="ann", members__kind="bot")
  ```

  When the related table holds several kinds of row, name the kind in every filter through it, the branch for a wildcard or an empty value included. Two chained filters on the same column both have to match, so two spellings of one parameter usually return nothing.
- **Filtering through a many-to-many relation multiplies rows.** Use `Count(..., distinct=True)`, call `distinct()` after the last filter, and test the counts with two such filters in one request.
- **A query that starts at `Model.objects` has none of the view's limits.** Repeat the owner filter, and any exclusion the neighbouring endpoint has, in each new subquery and lookup helper. Test it with a second owner whose data would match.
- **Limit what a client can send.** Give a text filter a `max_length`, and a list or comma-separated parameter a maximum number of entries, counted after removing duplicates. Every entry that adds a `filter()` adds a join.
- **No query inside a loop over rows.** Read once with `pk__in` into a dict. Write with `bulk_create`, `bulk_update`, `add(*objects)` or `remove(*objects)`.

## Transactions

- **Put `try` outside `atomic()`.** An exception caught inside the block lets the writes made before it commit:

  ```python
  try:
      with transaction.atomic():
          replace_members(group, users)
  except MemberError as exc:
      return error_response(exc)
  ```

- **An expected `IntegrityError` needs its own nested `atomic()`.** Without that savepoint the outer transaction is broken. Look the other row up with `filter().first()`, since it may be gone again, and never decide by the text of the database error.
- **Checking and then creating lets two requests through.** Use `get_or_create`, or `bulk_create(ignore_conflicts=True)` and read again.
- **Everything one request creates belongs in one transaction.** Helper rows written before it stay behind when the request is refused.
- **One `atomic()` around a batch fails as a whole.** After the first database error every later write fails too. Use one block per item when the items are independent.
- **Send messages, mail and events from `transaction.on_commit()`.** Sent inline, they go out even when the transaction rolls back, and once more for each retry.
- **Read `pk` before `delete()`.** Django sets it to `None` afterwards, so write the audit record, and build anything that reads the instance, first.

## Requests and Responses

- **An `@action` with several methods names each method and never writes in an `else`.** HEAD runs the GET handler with `request.method == "HEAD"`, so an `else` that writes also runs on a HEAD request. For OPTIONS, `view.action` is `"metadata"`. A permission map keyed by action needs both cases, and its default must refuse.
- **A value from the request, the token or an identity header can be `None`.** Convert it once where it enters: `None` is not `False` inside a `Q` or an argument. `if value is not None and value != expected` lets a missing value through, so refuse a missing one.
- **Test a blank parameter in the form the view passes it.** With `data=request.query_params`, a `CharField(required=False)` treats `?name=` as not sent. With a plain dict (`query_params.dict()`, a JSON body) it answers 400, so add `allow_blank=True` there and treat a blank as not sent, in cross-field checks too. Where no filter means "act on everything", refuse a blank explicitly.
- **Every parameter a serializer declares must be used.** Raise a cross-field error under the field's name: `{"name": "..."}`.
- **Each service error gets its own status.** A conflict with the current state is 409, something missing is 404, and a failure of the server stays a 5xx. Catch the service's own exception classes, never `Exception`. When a service starts to raise a new one, check every view that calls it.

## Logs

- **Redact at every depth.** Secrets sit in nested dicts and lists. Compare header names in one spelling, because `X-Api-Key` and `x_api_key` are the same header. User names and mail addresses are personal data.
- **Fix every place that logs the value.** Middleware and exception handlers usually log it as well. Log text a client sent with `%r`, so a line break in it cannot forge a log line.

## Tests

- **A test must fail when the code is broken.** Check the value and the number of results, not only that a key exists or that nothing was raised. A loop over results passes when there are none, so check the length first. Add a row the filter must leave out.
- **`TestCase` never commits.** `on_commit` callbacks run only inside `captureOnCommitCallbacks(execute=True)`.
- **A rollback does not clear class attributes or module caches.** Clear them in `setUp`, above all before `assertNumQueries`.
- **`Model.DoesNotExist` is neither a `RuntimeError` nor a `ValueError`.** Expect the exact class.
- **`exists()` and `count()` run other SQL than reading the rows.** To test a query, evaluate it with `list()`.
- **To test a rollback, make the last write fail.** When the first step fails, there is nothing to roll back.
- **Deleting a row in a test deletes its `CASCADE` children too.** Putting the parent back does not restore them.
- **A new setting that changes behaviour needs `override_settings`** in every test class that reaches that code.
- **`RequestFactory.delete(path, data)` sends the data as the body.** Put query parameters in the URL.
