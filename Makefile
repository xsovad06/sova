.PHONY: serve dev test lint lint-bash lint-py lint-js lint-imports format check check-fast install-deps sync setup help css css-watch marketplace commands-render skills-render test-ci test-redundancy next-version changelog

SHELL := /bin/bash

# Prefer tools on PATH (virtualenv, pipx); fall back to user-base.
RUFF := $(or $(shell command -v ruff 2>/dev/null),$(shell python3 -m site --user-base 2>/dev/null)/bin/ruff)
LINT_IMPORTS := $(or $(shell command -v lint-imports 2>/dev/null),$(shell python3 -m site --user-base 2>/dev/null)/bin/lint-imports)
PYTEST := $(or $(shell command -v pytest 2>/dev/null),$(shell python3 -m site --user-base 2>/dev/null)/bin/pytest)

# Worker count for test-py's pytest-xdist run. Override with `make test-py PYTEST_WORKERS=4`,
# or set the pytest-xdist-native PYTEST_XDIST_AUTO_NUM_WORKERS env var. Defaults to 2 so
# concurrent test-py runs on one machine do not each claim every core (issue #1156). It does
# not apply to `make check`, which goes through test-ci's `-n auto` to stay identical to CI
# (issue #1209). `-n auto` reads PYTEST_XDIST_AUTO_NUM_WORKERS too, which SOVA sets for every
# check it runs and agent it starts (`testing.check_workers`, issue #1191).
PYTEST_WORKERS ?= $(or $(PYTEST_XDIST_AUTO_NUM_WORKERS),2)

# ── Main targets ──────────────────────────────────────────────

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

serve: ## Start the dashboard (http://localhost:8111)
	sova dashboard

dev: ## Start the dashboard with auto-reload
	sova dashboard --reload

test: test-bash test-py ## Run all tests

check: lint test-bash test-ci ## Run linter + tests (uses the same pytest invocation as CI; see docs/testing-guidelines.md)

# The inner-loop check (issue #1695): the linters, then only the test files scripts/affected_tests.py selects
# for the files this branch changed against its merge base with CHECK_FAST_BASE. The selector prints `tests/`
# when the whole suite must run (a conftest, a dependency, a file it cannot map, an unreadable base) and nothing
# for a change no test covers (documentation). The pytest flags are test-ci's without coverage, so a test times
# out and shares workers the same way in both. It is not the gate: `make check` and the CI run a merge needs run everything.
# A selector that fails runs the whole suite rather than nothing, and selected files that collect no test (a new,
# still-empty test file: pytest's exit code 5) pass with a note. The selector runs under the system python3 like the Makefile's other
# scripts (it needs only Python 3.9, MIN_PYTHON) and names the interpreter when it is older than that.
# When the whole suite is selected in a run a SOVA agent started (SOVA_AGENT_RUN), it runs in the machine-wide check
# turn (`sova checks turn`, issue #1749): while another full check runs, it ends after a short wait with a NOT RUN
# message instead of slowing both. Selected files, a run started by hand and CI never wait.
CHECK_FAST_BASE ?= origin/main

check-fast: lint ## Run linter + only the tests this branch's changes select (the whole suite stays in `make check` and CI)
	@selected="$$(python3 scripts/affected_tests.py --base $(CHECK_FAST_BASE))" || { \
		echo "check-fast: the test selector failed, running the whole suite" >&2; selected=tests/; }; \
	if [ -z "$$selected" ]; then \
		echo "check-fast: no tests to run"; \
	else \
		turn=""; \
		if [ "$$selected" = "tests/" ] && [ -n "$$SOVA_AGENT_RUN" ]; then \
			if sova checks turn --help >/dev/null 2>&1; then turn="sova checks turn --"; \
			else echo "check-fast: the installed sova has no 'checks turn', not waiting for other full checks" >&2; fi; \
		fi; \
		status=0; $$turn $(PYTEST) $$selected -n auto -q --timeout=60 || status=$$?; \
		if [ "$$status" -eq 5 ]; then echo "check-fast: the selected test files collect no tests"; status=0; fi; \
		exit "$$status"; \
	fi

# ── Testing ───────────────────────────────────────────────────

test-bash: lint-bash ## Validate bash scripts (shellcheck + --help); fails when any script fails --help (CI's Static Checks runs it)
	@echo ""
	@echo "-- bash scripts --help --"
	@failed=0; \
	for f in invariants/*.sh .github/scripts/*.sh; do \
		printf "  %-38s" "$$f"; \
		if bash "$$f" --help >/dev/null 2>&1; then echo "ok"; else echo "FAIL"; failed=$$((failed + 1)); fi; \
	done; \
	if [ "$$failed" -gt 0 ]; then echo "test-bash: $$failed script(s) failed --help" >&2; exit 1; fi

test-py: ## Run pytest suite (excludes runtime/evaluation)
	$(PYTEST) tests/ -v -m "not runtime and not evaluation" -n $(PYTEST_WORKERS)

# test-ci's coverage flags. CI's py3.14 leg runs `make test-ci TEST_CI_COVERAGE=`: only the 3.12 leg's
# coverage.xml is uploaded, and the same tests and gates run without measuring it (issue #1622). A plain `=`, not
# `?=`: a command-line override still wins, but an exported TEST_CI_COVERAGE in a shell or an agent environment
# cannot silently drop coverage from `make check` or the leg that uploads coverage.xml. --cov-fail-under is the
# coverage floor (#1679): line coverage was 96% when it was set, and the floor sits two points below it.
TEST_CI_COVERAGE = --cov=sova --cov-report=xml --cov-report=term:skip-covered --cov-fail-under=94

test-ci: ## Run the pytest invocation CI's matrix legs and `make check` use (coverage by default; CI's 3.14 leg clears TEST_CI_COVERAGE)
	COVERAGE_CORE=sysmon $(PYTEST) tests/ -n auto -q $(TEST_CI_COVERAGE) --durations=25 --timeout=60

test-runtime: ## Run runtime tests (manual)
	$(PYTEST) tests/ -v -m "runtime" --timeout=120

test-all: ## Run ALL tests including runtime
	$(PYTEST) tests/ -v --timeout=120

test-codex-smoke: ## Run the opt-in Codex CLI smoke test (requires: codex CLI installed and logged in)
	SOVA_CODEX_SMOKE=1 $(PYTEST) tests/runtime/test_codex_smoke.py -v -m codex_smoke

test-evaluation: ## Run the model-evaluation harness against live providers (requires: SOVA_EVAL_MODEL_ID and provider credentials)
	SOVA_EVAL_LIVE=1 $(PYTEST) tests/evaluation/ -v -s -m evaluation

# The redundancy report (issue #1816): the suite once with per-test coverage, then the tests whose coverage other tests
# of the same file repeat, in $(REDUNDANCY_DIR)/report.md. On demand only, on an otherwise idle machine: it runs the
# whole suite under a slower tracer than test-ci's, so neither `make check` nor CI runs it. COVERAGE_CORE=ctrace
# because the sysmon core, the default on Python 3.14, records no per-test contexts. A failing test (pytest's exit
# code 1) is left out of the report rather than stopping it; any other failure stops here. Name some test files with
# REDUNDANCY_TESTS="tests/test_x.py tests/test_y.py".
REDUNDANCY_TESTS ?= tests/
REDUNDANCY_DIR ?= build/test-redundancy

test-redundancy: ## Report the tests that add no coverage of their own (slow, on demand; see docs/testing-guidelines.md)
	@mkdir -p "$(REDUNDANCY_DIR)"
	@rm -f "$(REDUNDANCY_DIR)/coverage.db" "$(REDUNDANCY_DIR)/junit.xml" "$(REDUNDANCY_DIR)/report.md"
	COVERAGE_CORE=ctrace COVERAGE_FILE="$(abspath $(REDUNDANCY_DIR))/coverage.db" $(PYTEST) $(REDUNDANCY_TESTS) -n auto -q \
		--cov=sova --cov-branch --cov-context=test --cov-report= --timeout=180 \
		-o junit_family=xunit1 --junitxml="$(abspath $(REDUNDANCY_DIR))/junit.xml" || [ $$? -eq 1 ]
	@python3 scripts/redundant_tests.py "$(REDUNDANCY_DIR)"

# ── Linting ───────────────────────────────────────────────────

lint: lint-bash lint-py lint-js lint-imports lint-tree ## Run all linters

lint-bash: ## ShellCheck on bash scripts (invariants, CI gate scripts, packaged `sova pr` phase scripts)
	shellcheck invariants/*.sh .github/scripts/*.sh sova/git/scripts/*.sh

lint-py: ## Ruff lint + format check
	$(RUFF) check sova/ tests/
	$(RUFF) format --check sova/ tests/

lint-imports: ## Import layering contract (import-linter, pyproject.toml); CI runs the same command
	$(LINT_IMPORTS)

lint-tree: ## Whole-tree invariant scans (every tracked file, not just a diff); CI's invariants job runs the same target
	bash invariants/no-double-dash.sh --all .
	bash invariants/file-encoding.sh --all .
	bash invariants/logger-name.sh --all .
	bash invariants/function-complexity.sh --all .

# A classic script is one a template loads with a plain <script src="/static/...">: the templates decide, so there is no
# list to keep here. That is static/js/core/ (templates/_core_scripts.html) and the corner widgets;
# their top-level names are globals. Every other file under static/js/ is an ES module, loaded by import().
# A classic script is compiled with vm.Script, as a browser parses it: `node --check file.js` detects module syntax and
# would accept an `export`, and CommonJS mode would accept a top-level `return`.
NODE_CHECK_SCRIPT := node -e "new (require('vm').Script)(require('fs').readFileSync(process.argv[1], 'utf8'), { filename: process.argv[1] })"
lint-js: ## Syntax-check dashboard JS (classic scripts as scripts, the rest of static/js/ as ES modules, inline template <script> blocks with Jinja stripped); needs node
	@command -v node >/dev/null || { echo "lint-js: node is required"; exit 1; }
	@classic=$$( { find sova/dashboard/static -maxdepth 1 -name '*.js' ! -name '*.min.js'; \
		grep -rhoE '<script src="/static/[^"]+\.js"' sova/dashboard/templates 2>/dev/null \
			| sed -E 's#^<script src="/static/#sova/dashboard/static/#; s#"$$##' | grep -v '\.min\.js$$'; } | sort -u ); \
	for f in $$classic; do \
		[ -f "$$f" ] || { echo "lint-js: $$f is loaded by a template but does not exist"; exit 1; }; \
		$(NODE_CHECK_SCRIPT) "$$f" || { echo "lint-js: syntax error in $$f (classic script)"; exit 1; }; \
	done; \
	for f in $$(find sova/dashboard/static/js -name '*.js' | sort); do \
		case " $$(echo $$classic) " in *" $$f "*) continue ;; esac; \
		node --input-type=module --check < "$$f" || { echo "lint-js: syntax error in $$f (ES module)"; exit 1; }; \
	done
	@python3 .github/scripts/lint_inline_js.py sova/dashboard/templates

# ── Formatting ────────────────────────────────────────────────

format: ## Auto-format Python code
	$(RUFF) format sova/ tests/
	$(RUFF) check --fix sova/ tests/

# ── CSS ───────────────────────────────────────────────────────

# An exact version, so the checked-in bundle is reproducible: tests/test_tailwind_bundle.py runs this
# same `css` recipe into a temporary TAILWIND_OUT and compares, and a floating `@3` would fail that test
# on every new 3.x release.
TAILWIND := tailwindcss@3.4.19
TAILWIND_OUT ?= sova/dashboard/static/tailwind.min.css

css: ## Rebuild Tailwind CSS (run after changing template classes)
	npx --yes $(TAILWIND) -o $(TAILWIND_OUT) --minify

css-watch: ## Watch and rebuild Tailwind CSS on template changes
	npx --yes $(TAILWIND) -o $(TAILWIND_OUT) --minify --watch

# ── Marketplace ───────────────────────────────────────────────

marketplace: ## Regenerate plugins/sova/ from sova/commands/data/commands/ (run after editing a published command)
	python3 -m sova.commands.marketplace_export

commands-render: ## Regenerate .claude/commands/ and .claude/guidance/ from sova/commands/data/ (run after editing a managed command or a guidelines/tech/ file)
	python3 -m sova.commands.self_render

skills-render: ## Regenerate .agents/skills/ from sova/commands/data/commands/ and sova/commands/data/skills/ (run after editing a managed command or skill)
	python3 -m sova.commands.skill_render

# ── Release ───────────────────────────────────────────────────

next-version: ## Print the next release version the conventional commits since the last vX.Y.Z tag call for
	@python3 scripts/changelog.py next-version

changelog: ## Regenerate CHANGELOG.md from conventional commits; RELEASE=X.Y.Z titles the unreleased commits as that release
	python3 scripts/changelog.py changelog $(if $(RELEASE),--release $(RELEASE))

# ── Setup ─────────────────────────────────────────────────────

setup: install-deps ## Set up development environment (deps + hooks)
	git config core.hooksPath .githooks
	@echo "Development environment ready. Run 'make check' to verify."

install-deps: ## Install/update all dependencies
	pip install -q -e ".[dev]"

# Extra pip arguments for `make sync`. Run it in a virtualenv; this is an escape hatch for a deliberate
# non-venv install, which also moves packages other tools on that interpreter depend on.
SYNC_PIP_ARGS ?=

sync: ## Install exactly the versions in uv.lock, as CI does (`uv export --locked --extra dev`); needs uv
	@command -v uv >/dev/null || { echo "sync: uv is required (https://docs.astral.sh/uv/)"; exit 1; }
	@constraints=$$(mktemp) && \
		uv export --locked --extra dev --no-emit-project --no-hashes --format requirements.txt -o "$$constraints" && \
		python3 -m pip install $(SYNC_PIP_ARGS) -c "$$constraints" -e ".[dev]"; \
		status=$$?; rm -f "$$constraints"; exit $$status
