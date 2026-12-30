# Contributing to SOVA

Thank you for your interest in contributing to SOVA. This guide covers the development setup, coding standards, and contribution process.

## No Bounty Program

SOVA has no bounty, reward, or paid-contribution program of any kind. There is no `/claim`, `/bounty`, or `/reward` command, and no bounty platform is connected to this repository. Any issue comment or pull request that claims otherwise is spam and is removed.

Issues are not assigned on request. Open a pull request with a real change and reference the issue in the description.

The `PR Quality Gate` workflow closes a pull request automatically when it:

- contains a bounty claim command (`/claim`, `/bounty`, `/reward`) at the start of a line in the description
- adds or edits a file named after a bounty (for example `BOUNTY.md` or `bounty-fix.md`)
- claims to close an issue while touching only community meta files (`CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `CODEOWNERS`, `LICENSE`) in the repository root, `.github/`, or `docs/`

Maintainer, collaborator, and bot pull requests are never evaluated. If a genuine contribution is closed by mistake, reply on the pull request and a maintainer will reopen it.

## Development Setup

### Prerequisites

- Python 3.12+
- [GitHub CLI](https://cli.github.com/) (`gh`): authenticated
- `git`
- `shellcheck` (for bash linting: `brew install shellcheck` on macOS)
- `node` (for the dashboard JS syntax check in `make lint`: `brew install node` on macOS; `make lint` fails without it)
- [`uv`](https://docs.astral.sh/uv/) (for `make sync`, which installs the exact dependency versions CI uses: `brew install uv` on macOS)

**Optional** (for AI-assisted workflows):
- [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) (`claude`): powers SOVA's slash commands and agent orchestration

### Quick Setup (collaborators)

```bash
git clone https://github.com/xsovad06/sova.git
cd sova
make setup    # Installs deps + configures git hooks
make sync     # Pin the environment to uv.lock, exactly as CI installs it
make check    # Verify everything works
```

`make sync` runs the same `uv export --locked --extra dev` CI runs and installs that as pip constraints. Run it inside a virtualenv (`python3 -m venv .venv && . .venv/bin/activate && make sync`): it pins every package it installs to the lock, which on a shared or system Python would also move packages other tools depend on. `SYNC_PIP_ARGS` passes extra flags to pip for a deliberate non-venv install. `sova doctor` warns ("dependency lock") when an installed package has drifted from `uv.lock`.

### Fork Setup (external contributors)

If you don't have push access to the main repo, work from a fork:

```bash
# 1. Fork on GitHub: https://github.com/xsovad06/sova/fork

# 2. Clone your fork
git clone https://github.com/YOUR_USERNAME/sova.git
cd sova

# 3. Add upstream remote
git remote add upstream https://github.com/xsovad06/sova.git
git fetch upstream

# 4. Set up dev environment
make setup

# 5. Create a feature branch
git checkout -b feat/my-feature upstream/main
```

To sync your fork with upstream before starting new work:

```bash
git fetch upstream
git checkout main
git merge upstream/main
git push origin main
```

### Running Checks

```bash
make check    # Lint + test (close to CI, run before submitting PR; see docs/testing-guidelines.md for what it does not cover)
make test     # Run all tests
make lint     # ShellCheck + Ruff + dashboard JS syntax check, inline template scripts included (needs node) + import layering contract + whole-tree invariant scans
make format   # Auto-format Python code
```

All checks must pass before submitting a PR. CI runs the same linters on every push, with only the tests your change selects. The required `Python Tests` check stays missing until a maintainer adds the `full-ci` label, which runs the whole suite before the merge.

### Environment Health Check

```bash
sova doctor   # Checks Python, git, gh CLI, hooks, config, dependency drift from uv.lock
```

## Code Style

### Python

- **Type hints** required on all function signatures
- **Line length**: 120 characters max
- **Formatter/linter**: Ruff (`make lint`, `make format`)
- **String formatting**: f-strings preferred
- **No emojis** in code, docs, or commit messages

### Bash (invariants, hooks)

- `set -euo pipefail` at the top of every script
- Always double-quote variables (`"$var"`, `"${arr[@]}"`)
- Must pass `shellcheck` with no warnings

### Markdown (commands, docs)

- ATX-style headings (`#`, `##`, `###`)
- Code blocks always specify a language
- No emojis

## Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/) format:

```
type(scope): short description
```

**Types**: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`

**Scopes**: `dashboard`, `commands`, `cli`, `core`, `adapters`, `roles`, `scheduler`, `config`, `db`, `ipc`, `knowledge`, `docs`

Examples:
- `feat(adapters): add Linear task source adapter`
- `fix(dashboard): correct cost tracking calculation`
- `docs(readme): update installation instructions`

**Enforced by git hooks**: the `commit-msg` hook rejects commits with `Co-Authored-By:` lines or AI branding. The `pre-push` hook runs `make lint` (the same linters as CI), command frontmatter, script permissions, the invariants and a gitleaks scan before pushing.

## Commit Signing (optional)

For verified commits on GitHub, set up GPG or SSH signing:

```bash
# GPG (if you already have a key)
git config --global commit.gpgsign true
git config --global user.signingkey YOUR_KEY_ID
# Upload public key: https://github.com/settings/gpg/new

# SSH (simpler alternative)
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/id_ed25519.pub
git config --global commit.gpgsign true
# Upload signing key: https://github.com/settings/ssh/new (type: Signing Key)
```

## Pull Request Process

1. Create a feature branch from `main`: `feat/<name>`, `fix/<name>`, or `refactor/<name>`
2. Make your changes with tests
3. Run `make check` and ensure all checks pass
4. Submit a PR linking the related issue (`Closes #<number>` in the body)
5. Include a "Test Plan" section describing how to verify the changes
6. Address review feedback

**From a fork**: push to your fork, then open a PR against `xsovad06/sova:main`. GitHub will run CI automatically on fork PRs.

```bash
git push origin feat/my-feature
gh pr create --repo xsovad06/sova
```

## Releases

The version comes from git tags through `setuptools-scm`; there is no version field to edit. To cut a release (maintainers):

```bash
make next-version                 # The version the conventional commits since the last tag call for
make changelog RELEASE=X.Y.Z      # Regenerate CHANGELOG.md with the unreleased commits under X.Y.Z
make marketplace                  # The plugin's version follows the newest CHANGELOG release
python3 scripts/screenshots/capture.py   # Retake the README and docs pictures; look at them before the commit
git tag vX.Y.Z                    # After the CHANGELOG commit lands on main, then push the tag
```

`next-version` bumps minor for a `feat`, patch otherwise, and major for a breaking change (`type!:` or a `BREAKING CHANGE:` footer; minor before 1.0). The first release is 0.1.0. A maintainer may choose another number; pass it as `RELEASE`. `RELEASE` must be newer than the latest tag. Until the tag exists, a plain `make changelog` keeps the pending release heading; once it does, the section is dated by the tag (an annotated tag's own date), so run `make changelog` again after tagging and commit any date change.

## Reporting Issues

Use the [issue templates](https://github.com/xsovad06/sova/issues/new/choose) for:
- **Bug reports**: include steps to reproduce, expected vs actual behavior
- **Feature requests**: describe the objective and acceptance criteria
- **Tasks**: for implementation work with clear scope

## Testing

- Tests live in `tests/` and use pytest with async support
- Run with `make test` or `pytest tests/`
- New features should include tests
- Bash invariant scripts should handle `--help` gracefully

## Troubleshooting

**"shellcheck: command not found"**: Install with `brew install shellcheck` (macOS) or `apt install shellcheck` (Linux).

**Git hooks not running**: Run `make setup` or `git config core.hooksPath .githooks`. Verify with `sova doctor`.

**"lint-js: node is required"**: Install node (`brew install node` on macOS, `apt install nodejs` on Linux). It is only used to syntax-check the dashboard JS.

**Ruff not found**: Ensure dev dependencies are installed: `pip install -e ".[dev]"` or `make install-deps`.

**Tests fail with import errors**: The package must be installed in editable mode: `pip install -e ".[dev]"`.

## AI-Assisted Development

If you use Claude Code, see [CLAUDE.md](CLAUDE.md) for SOVA-specific slash commands (`/develop`, `/test`, `/review`, `/pr`, etc.) and agent orchestration workflows. The commands work on any project SOVA is installed into.

## Questions?

File an [issue](https://github.com/xsovad06/sova/issues).
