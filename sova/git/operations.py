"""Git and GitHub CLI operations: backward-compatible re-exports.

Split into focused modules:
- branch.py: branch management, commit, push
- pr.py: pull request operations via gh CLI
- rebase.py: rebase with LLM-assisted conflict resolution
"""

from sova.git.branch import (
    DivergenceCheck as DivergenceCheck,
)
from sova.git.branch import (
    DivergenceStatus as DivergenceStatus,
)
from sova.git.branch import (
    check_branch_divergence as check_branch_divergence,
)
from sova.git.branch import (
    commit as commit,
)
from sova.git.branch import (
    create_branch as create_branch,
)
from sova.git.branch import (
    get_current_branch as get_current_branch,
)
from sova.git.branch import (
    is_push_rejection as is_push_rejection,
)
from sova.git.branch import (
    list_dropped_commits as list_dropped_commits,
)
from sova.git.branch import (
    push as push,
)
from sova.git.branch import (
    rebase as rebase,
)
from sova.git.branch import (
    sync_branch as sync_branch,
)
from sova.git.diff import (
    parse_diff_lines as parse_diff_lines,
)
from sova.git.merge import (
    MergeQueueStatus as MergeQueueStatus,
)
from sova.git.merge import (
    MergeResult as MergeResult,
)
from sova.git.merge import (
    delete_remote_branch as delete_remote_branch,
)
from sova.git.merge import (
    detect_merge_queue as detect_merge_queue,
)
from sova.git.merge import (
    handle_post_merge_state as handle_post_merge_state,
)
from sova.git.merge import (
    merge_pr as merge_pr,
)
from sova.git.merge import (
    poll_merge_queue as poll_merge_queue,
)
from sova.git.merge import (
    should_use_merge_queue as should_use_merge_queue,
)
from sova.git.pr import (
    _GH_STATE_MAP as _GH_STATE_MAP,
)
from sova.git.pr import (
    CheckConclusion as CheckConclusion,
)
from sova.git.pr import (
    CheckStatus as CheckStatus,
)
from sova.git.pr import (
    CICheck as CICheck,
)
from sova.git.pr import (
    PRDiffTooLargeError as PRDiffTooLargeError,
)
from sova.git.pr import (
    PRInfo as PRInfo,
)
from sova.git.pr import (
    PRStatus as PRStatus,
)
from sova.git.pr import (
    UnknownCommitError as UnknownCommitError,
)
from sova.git.pr import (
    assign_pr as assign_pr,
)
from sova.git.pr import (
    create_pr as create_pr,
)
from sova.git.pr import (
    find_pr_for_issue as find_pr_for_issue,
)
from sova.git.pr import (
    get_ci_checks as get_ci_checks,
)
from sova.git.pr import (
    get_ci_checks_for_sha as get_ci_checks_for_sha,
)
from sova.git.pr import (
    get_ci_checks_with_head as get_ci_checks_with_head,
)
from sova.git.pr import (
    get_ci_failure_logs as get_ci_failure_logs,
)
from sova.git.pr import (
    get_pr_base_branch as get_pr_base_branch,
)
from sova.git.pr import (
    get_pr_body as get_pr_body,
)
from sova.git.pr import (
    get_pr_branch as get_pr_branch,
)
from sova.git.pr import (
    get_pr_branch_and_head_sha as get_pr_branch_and_head_sha,
)
from sova.git.pr import (
    get_pr_diff as get_pr_diff,
)
from sova.git.pr import (
    get_pr_files as get_pr_files,
)
from sova.git.pr import (
    get_pr_head_sha as get_pr_head_sha,
)
from sova.git.pr import (
    get_pr_status as get_pr_status,
)
from sova.git.pr import (
    get_pr_title_body_state as get_pr_title_body_state,
)
from sova.git.pr import (
    sha_has_workflow_runs as sha_has_workflow_runs,
)
from sova.git.pr import (
    update_pr_body as update_pr_body,
)
from sova.git.rebase import (
    RebaseResult as RebaseResult,
)
from sova.git.rebase import (
    rebase_with_conflict_resolution as rebase_with_conflict_resolution,
)
from sova.git.worktree import (
    find_worktree_by_branch as find_worktree_by_branch,
)
from sova.git.worktree import (
    resolve_worktree_conflict as resolve_worktree_conflict,
)
