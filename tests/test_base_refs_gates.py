"""Step gates count the branch's own commits when the local base trails ``origin/<base>``."""

from __future__ import annotations

from unittest.mock import MagicMock

from sova.core.steps.validate import ValidateStep
from tests.conftest import InvariantRepo


async def test_validate_does_not_count_a_newer_bases_commits_as_the_branchs_own(invariant_repo: InvariantRepo) -> None:
    repo = invariant_repo
    repo.start_branch()
    repo.move_base({"base.py": "base\n"})
    repo.git("fetch", "-q")
    repo.git("merge", "-q", "--ff-only", "origin/main")
    ctx = MagicMock(base_branch="main", working_dir=repo.dir)

    result = await ValidateStep().validate_output(ctx)

    assert (result.passed, result.reason) == (False, "No commits ahead of base after validation")
