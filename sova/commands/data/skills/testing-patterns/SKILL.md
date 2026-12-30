---
name: testing-patterns
description: "Test conventions for {{ project_name }}: pytest patterns, mock strategies, fixture patterns. Auto-activates when writing or modifying test files."
allowed_tools: Read, Grep, Glob, Bash, Edit, Write
---

# Testing Patterns

When writing or modifying test files, follow these conventions.

## Running Tests

```bash
{{ test_cmd }}
```

## Key Principles

- Write tests that verify behavior, not implementation details
- Use descriptive test names that explain the scenario and expected outcome
- Each test should be independent and not rely on execution order
- Prefer real implementations over mocks when practical
- Mock at system boundaries (external APIs, network, clock), not internal interfaces
- Prefer the framework's test database (a real test DB, an in-memory engine) over mocking the database

## Before Adding a Test

- List the scenarios the change must handle (success, failure, edge case) before writing a test: each gets one test, or one case of a parametrized test, and only when no existing test already proves it
- Scenarios that share a set-up, several failures of the same call, and a test that differs only in its values from an existing test or from another one you are writing are cases of one parametrized test (parametrize the existing one if it is not yet), never a function each
- When the change removes or replaces behavior, remove the tests of the old behavior in the same change: delete them, or turn them into the tests of the new behavior instead of adding a second set. Never delete a test only to make a failing check pass
- Do not write a test whose only assertion is that a mock was called: assert the result. When the call is the contract (a write, a send, a spawn the code exists to produce), assert what it was called with (`assert_called_once_with`), so the test fails when the code skips the side effect
- No test asserting that a phrase exists in documentation or other prose, unless another component parses that phrase; no test asserting only that an attribute or import exists
- To meet a coverage gate, add cases to the tests that already set up the uncovered path, and assert the result, never only that a line ran

## Fixture Patterns

- A fixture several test files use goes in the nearest `conftest.py`; a helper they share goes in one module they import. Keep single-file ones local, and never copy one into another file
- Use `autouse=True` fixtures sparingly: only for setup/teardown that every test needs
- Name fixtures descriptively: `mock_api_client` not `client`

## Mock Rules

- Patch at the import site, not the definition site
- Always use `patch.object()` for methods on instances

## Test Organization

- Group related tests with classes
- Keep test files focused on one module or feature
- New tests import at the top of the file; import inside a test only when the test needs the import to happen there, and say why in a comment

## Negative Control

For a test written after the code it covers: break the covered line with a change that keeps the module importable, run the test, and confirm it fails on an assertion for the expected behavior, not with a syntax, import, or collection error. Restore the line, and confirm with `git diff` that the mutation is gone. A test that stays green with the line broken does not cover it.
