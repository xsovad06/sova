"""Step: Revalidate. The pre-push validation again, when the fixes for the pre-push review moved the branch.

It also runs on an unmoved branch whose HEAD the hook never passed at: a second chance before the push.
"""

from __future__ import annotations

from sova.core.context import ExecutionContext
from sova.core.steps._commit_fold import _head_sha
from sova.core.steps.validate import ValidateStep


class RevalidateStep(ValidateStep):
    name = "revalidate"

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        # Once pushed the pre-push phase is over; before that a completed run proves nothing about a moved HEAD.
        if {self.name, "push"} <= ctx.completed_steps:
            return True
        return bool(ctx.validated_head) and await _head_sha(ctx.working_dir) == ctx.validated_head
