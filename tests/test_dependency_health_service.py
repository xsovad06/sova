"""Tests for sova.dashboard.services.dependency_health_service."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from sova.dashboard.services import dependency_health_service as svc


class TestParseVersion:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("1.2.3", (1, 2, 3), id="parses-semver"),
            pytest.param("v1.2.3", (1, 2, 3), id="parses-with-prefix"),
            pytest.param("1.2.3-beta.1", (1, 2, 3), id="parses-with-prerelease-suffix"),
            pytest.param(None, None, id="none-input"),
            pytest.param("not-a-version", None, id="unparseable"),
            pytest.param("", None, id="empty-string"),
            # Takes the first three-part run.
            ("1.2.x3.4.5", (3, 4, 5)),
            ("12.34.567.8", (12, 34, 567)),
            ("1..2.3.4", (2, 3, 4)),
            (".1.2.3", (1, 2, 3)),
            ("1.2.3.", (1, 2, 3)),
            ("1.2", None),
            ("1.2.", None),
        ],
    )
    def test_parse_version(self, raw: str | None, expected: tuple[int, int, int] | None) -> None:
        assert svc._parse_version(raw) == expected

    def test_component_digit_bound(self) -> None:
        assert svc._parse_version("1" * 18 + ".0.0") == (int("1" * 18), 0, 0)
        assert svc._parse_version("1" * 19 + ".0.0") is None

    def test_parse_version_adversarial(self) -> None:
        """python:S8786/S5852 pinning: linear time on long digit runs, and no unbounded int() on them."""
        import time

        start = time.monotonic()
        assert svc._parse_version("v" + "1" * 20000) is None
        assert svc._parse_version("9" * 50000 + ".x") is None
        assert svc._parse_version("1." * 50000) == (1, 1, 1)
        # A complete three-part number whose component exceeds int()'s 4300-digit limit must not raise.
        assert svc._parse_version("1" * 5000 + ".1.1") is None
        assert svc._parse_version("1.1." + "1" * 5000) is None
        assert svc._lag_category("1" * 5000 + ".1.1", "2.0.0") == "unknown"
        # The linear scan takes a few ms here; a quadratic one takes seconds, so the bound stays tight.
        assert time.monotonic() - start < 0.25


class TestParseRequirement:
    """python:S8786 regex-DoS avoidance pinning for _parse_requirement (issue #1193)."""

    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            pytest.param("requests==2.31.0", ("requests", "2.31.0"), id="simple-requirement"),
            pytest.param("sova[dev]>=1.0.0", ("sova", None), id="requirement-with-extra-bracket"),
            pytest.param("package  [extra]  ~=  1.2", ("package", None), id="requirement-with-spaces"),
            pytest.param("just-a-name", ("just-a-name", None), id="requirement-no-operator-returns-name-only"),
            pytest.param("[extra]==1.0", None, id="requirement-no-name-returns-none"),
        ],
    )
    def test_parse_requirement(self, line: str, expected: tuple[str, str | None] | None) -> None:
        assert svc._parse_requirement(line) == expected

    def test_requirement_adversarial(self) -> None:
        import time

        start = time.monotonic()
        svc._parse_requirement("a" * 20000 + " " * 20000)
        assert time.monotonic() - start < 2.0


class TestLagCategory:
    @pytest.mark.parametrize(
        ("current", "latest", "expected"),
        [
            pytest.param("1.2.3", "1.2.3", "up_to_date", id="up-to-date"),
            pytest.param("2.0.0", "1.2.3", "up_to_date", id="current-ahead-of-latest"),
            pytest.param("1.0.0", "2.0.0", "major", id="major-behind"),
            pytest.param("1.1.0", "1.2.0", "minor", id="minor-behind"),
            pytest.param("1.2.1", "1.2.3", "patch", id="patch-behind"),
            pytest.param(None, "1.2.3", "unknown", id="unknown-when-current-missing"),
            pytest.param("1.2.3", None, "unknown", id="unknown-when-latest-missing"),
        ],
    )
    def test_lag_category(self, current: str | None, latest: str | None, expected: str) -> None:
        assert svc._lag_category(current, latest) == expected


def _days_ago_iso(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


class TestIsStale:
    @pytest.mark.parametrize(
        ("published_at", "expected"),
        [
            pytest.param(_days_ago_iso(10), False, id="recent-not-stale"),
            pytest.param(_days_ago_iso(400), True, id="old-is-stale"),
            pytest.param(None, False, id="none-not-stale"),
            pytest.param("not-a-date", False, id="malformed-not-stale"),
        ],
    )
    def test_is_stale(self, published_at: str | None, expected: bool) -> None:
        assert svc._is_stale(published_at) is expected


class TestComputeUrgency:
    @pytest.mark.parametrize(
        ("lag", "deprecated", "vulnerable", "stale", "expected"),
        [
            pytest.param("up_to_date", False, False, False, 0, id="up-to-date-no-flags"),
            pytest.param("major", False, False, False, 40, id="major-behind"),
            pytest.param("minor", False, False, False, 15, id="minor-behind"),
            pytest.param("patch", False, False, False, 5, id="patch-behind"),
            pytest.param("up_to_date", True, False, False, 40, id="deprecated-adds"),
            pytest.param("up_to_date", False, True, False, 40, id="vulnerable-adds"),
            pytest.param("up_to_date", False, False, True, 15, id="stale-adds"),
            pytest.param("major", True, True, True, 100, id="clamped-to-100"),
        ],
    )
    def test_compute_urgency(self, lag: str, deprecated: bool, vulnerable: bool, stale: bool, expected: int) -> None:
        assert svc._compute_urgency(lag, deprecated, vulnerable, stale) == expected


class TestScanNpm:
    def test_manifest_only(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text(
            json.dumps({"dependencies": {"react": "18.2.0"}, "devDependencies": {"jest": "~29.0.0"}})
        )
        result = svc._scan_npm(tmp_path)
        # A bare version with no range prefix is an exact pin; a range (`~29.0.0`)
        # is not the installed version, so it is reported as unresolved (None).
        assert result == {"react": "18.2.0", "jest": None}

    def test_lockfile_preferred_over_manifest(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text(json.dumps({"dependencies": {"react": "^18.0.0"}}))
        (tmp_path / "package-lock.json").write_text(
            json.dumps(
                {
                    "packages": {
                        "": {},
                        "node_modules/react": {"version": "18.2.0"},
                        "node_modules/@scope/pkg": {"version": "1.0.0"},
                    }
                }
            )
        )
        result = svc._scan_npm(tmp_path)
        assert result["react"] == "18.2.0"

    def test_transitive_lockfile_entries_excluded(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text(json.dumps({"dependencies": {"react": "^18.0.0"}}))
        (tmp_path / "package-lock.json").write_text(
            json.dumps(
                {
                    "packages": {
                        "": {},
                        "node_modules/react": {"version": "18.2.0"},
                        "node_modules/@scope/pkg": {"version": "1.0.0"},
                    }
                }
            )
        )
        result = svc._scan_npm(tmp_path)
        assert "@scope/pkg" not in result

    def test_direct_dep_missing_from_lockfile_falls_back_to_manifest(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text(json.dumps({"dependencies": {"react": "^18.0.0", "lodash": "4.17.0"}}))
        (tmp_path / "package-lock.json").write_text(
            json.dumps(
                {
                    "packages": {
                        "": {},
                        "node_modules/react": {"version": "18.2.0"},
                    }
                }
            )
        )
        result = svc._scan_npm(tmp_path)
        assert result["react"] == "18.2.0"
        # lodash falls back to the manifest, which pins an exact version.
        assert result["lodash"] == "4.17.0"

    def test_no_manifest_returns_empty(self, tmp_path: Path) -> None:
        assert svc._scan_npm(tmp_path) == {}

    def test_malformed_manifest_returns_empty(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text("{not valid json")
        assert svc._scan_npm(tmp_path) == {}

    def test_non_utf8_manifest_raises_rather_than_reading_as_empty(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_bytes(b'{"dependencies": {"react\xff": "18.0.0"}}')
        with pytest.raises(svc.ManifestUnreadableError) as excinfo:
            svc._scan_npm(tmp_path)
        assert excinfo.value.path == tmp_path / "package.json"

    def test_non_utf8_lockfile_falls_back_to_manifest(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text(json.dumps({"dependencies": {"react": "18.0.0"}}))
        (tmp_path / "package-lock.json").write_bytes(b'{"packages": \xff}')
        assert svc._scan_npm(tmp_path) == {"react": "18.0.0"}

    def test_malformed_lockfile_falls_back_to_manifest(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text(json.dumps({"dependencies": {"react": "18.0.0"}}))
        (tmp_path / "package-lock.json").write_text("{not valid json")
        result = svc._scan_npm(tmp_path)
        assert result == {"react": "18.0.0"}


class TestScanPython:
    def test_requirements_txt_pinned(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_text("requests==2.31.0\n# a comment\n-e .\nflask>=2.0.0\n")
        result = svc._scan_python(tmp_path)
        assert result["requests"] == "2.31.0"
        # `>=` is a range, not an exact pin, so the boundary is not reported as installed.
        assert result["flask"] is None

    def test_requirements_txt_no_version(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_text("requests\n")
        result = svc._scan_python(tmp_path)
        assert result["requests"] is None

    def test_pyproject_project_dependencies(self, tmp_path: Path) -> None:
        (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["requests==2.31.0", "flask"]\n')
        result = svc._scan_python(tmp_path)
        assert result["requests"] == "2.31.0"
        assert result["flask"] is None

    def test_pyproject_poetry_dependencies(self, tmp_path: Path) -> None:
        (tmp_path / "pyproject.toml").write_text('[tool.poetry.dependencies]\npython = "^3.12"\nrequests = "2.31.0"\n')
        result = svc._scan_python(tmp_path)
        assert "python" not in result
        assert result["requests"] == "2.31.0"

    def test_pyproject_poetry_range_dependency_is_unresolved(self, tmp_path: Path) -> None:
        (tmp_path / "pyproject.toml").write_text('[tool.poetry.dependencies]\nrequests = "^2.31.0"\n')
        result = svc._scan_python(tmp_path)
        # `^2.31.0` is a range, not an exact pin, so it is reported as unresolved.
        assert result["requests"] is None

    def test_no_files_returns_empty(self, tmp_path: Path) -> None:
        assert svc._scan_python(tmp_path) == {}

    @pytest.mark.parametrize("name", ["requirements.txt", "pyproject.toml"])
    def test_non_utf8_manifest_raises_rather_than_reading_as_empty(self, tmp_path: Path, name: str) -> None:
        (tmp_path / name).write_bytes(b"requests==2.31.0\n# caf\xe9\n")
        with pytest.raises(svc.ManifestUnreadableError) as excinfo:
            svc._scan_python(tmp_path)
        assert excinfo.value.path == tmp_path / name
        assert str(tmp_path / name) in str(excinfo.value)

    def test_requirements_takes_precedence_over_pyproject(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_text("requests==2.31.0\n")
        (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["requests==1.0.0"]\n')
        result = svc._scan_python(tmp_path)
        assert result["requests"] == "2.31.0"


class TestScanManifests:
    def test_empty_project(self, tmp_path: Path) -> None:
        assert svc.scan_manifests(tmp_path) == {}

    def test_mixed_ecosystems(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text(json.dumps({"dependencies": {"react": "18.2.0"}}))
        (tmp_path / "requirements.txt").write_text("requests==2.31.0\n")
        result = svc.scan_manifests(tmp_path)
        assert set(result.keys()) == {"npm", "pypi"}


class TestPackageHealthBuilders:
    def test_npm_health_up_to_date(self) -> None:
        data = {
            "dist-tags": {"latest": "1.0.0"},
            "versions": {"1.0.0": {"license": "MIT"}},
            "time": {"1.0.0": (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()},
        }
        pkg = svc._npm_package_health("foo", "1.0.0", data)
        assert pkg.lag_category == "up_to_date"
        assert pkg.deprecated is False
        assert pkg.license == "MIT"
        assert pkg.urgency == 0

    def test_npm_health_deprecated(self) -> None:
        data = {
            "dist-tags": {"latest": "1.0.0"},
            "versions": {"1.0.0": {"deprecated": "use bar instead"}},
            "time": {},
        }
        pkg = svc._npm_package_health("foo", "1.0.0", data)
        assert pkg.deprecated is True
        assert pkg.urgency == 40

    def test_npm_health_fetch_failed(self) -> None:
        pkg = svc._npm_package_health("foo", "1.0.0", None)
        assert pkg.lag_category == "unknown"
        assert pkg.latest_version is None
        assert pkg.urgency == 0

    def test_pypi_health_major_behind(self) -> None:
        data = {
            "info": {"version": "2.0.0", "classifiers": [], "license": "Apache-2.0"},
            "releases": {"2.0.0": [{"upload_time_iso_8601": "2026-01-01T00:00:00Z"}]},
        }
        pkg = svc._pypi_package_health("foo", "1.0.0", data)
        assert pkg.lag_category == "major"
        assert pkg.license == "Apache-2.0"
        assert pkg.urgency == 40

    def test_pypi_health_inactive_classifier_is_deprecated(self) -> None:
        data = {
            "info": {"version": "1.0.0", "classifiers": ["Development Status :: 7 - Inactive"]},
            "releases": {"1.0.0": []},
        }
        pkg = svc._pypi_package_health("foo", "1.0.0", data)
        assert pkg.deprecated is True

    def test_pypi_health_fetch_failed(self) -> None:
        pkg = svc._pypi_package_health("foo", "1.0.0", None)
        assert pkg.lag_category == "unknown"


class TestGetSnapshot:
    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        svc._cache.clear()
        yield
        svc._cache.clear()

    async def test_disabled_returns_empty(self, tmp_path: Path) -> None:
        result = await svc.get_snapshot(tmp_path, enabled=False, cache_ttl_minutes=30, registry_timeout_seconds=10)
        assert result.enabled is False
        assert result.total == 0

    async def test_no_manifests_returns_empty_enabled(self, tmp_path: Path) -> None:
        result = await svc.get_snapshot(tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10)
        assert result.enabled is True
        assert result.total == 0
        assert result.ecosystems == []

    async def test_non_utf8_manifest_fails_the_scan_and_caches_nothing(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_bytes(b"requests==2.31.0\n# caf\xe9\n")
        with pytest.raises(svc.ManifestUnreadableError):
            await svc.get_snapshot(tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10)
        assert tmp_path not in svc._cache

    async def test_scans_and_caches(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_text("requests==2.31.0\n")
        fake_pkg = svc.PackageHealth("requests", "pypi", "2.31.0", "2.31.0", "up_to_date", False, False, None, None, 0)
        with patch.object(svc, "_fetch_all_packages", new=AsyncMock(return_value=([fake_pkg], 0))) as mock_fetch:
            result1 = await svc.get_snapshot(tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10)
            result2 = await svc.get_snapshot(tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10)
        assert result1.total == 1
        assert result2.total == 1
        mock_fetch.assert_called_once()

    async def test_force_refresh_bypasses_cache(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_text("requests==2.31.0\n")
        fake_pkg = svc.PackageHealth("requests", "pypi", "2.31.0", "2.31.0", "up_to_date", False, False, None, None, 0)
        with patch.object(svc, "_fetch_all_packages", new=AsyncMock(return_value=([fake_pkg], 0))) as mock_fetch:
            await svc.get_snapshot(tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10)
            await svc.get_snapshot(
                tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10, force_refresh=True
            )
        assert mock_fetch.call_count == 2

    async def test_health_percent_calculation(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_text("a==1.0.0\nb==1.0.0\n")
        packages = [
            svc.PackageHealth("a", "pypi", "1.0.0", "1.0.0", "up_to_date", False, False, None, None, 0),
            svc.PackageHealth("b", "pypi", "1.0.0", "2.0.0", "major", False, False, None, None, 40),
        ]
        with patch.object(svc, "_fetch_all_packages", new=AsyncMock(return_value=(packages, 0))):
            result = await svc.get_snapshot(tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10)
        assert result.total == 2
        assert result.up_to_date == 1
        assert result.major_behind == 1
        assert result.health_percent == 50.0
        # Packages sorted by urgency descending
        assert result.packages[0].name == "b"

    @pytest.mark.parametrize(
        ("lag", "deprecated", "vulnerable", "stale", "healthy"),
        [
            pytest.param("up_to_date", False, False, False, True, id="clean"),
            pytest.param("up_to_date", False, False, True, True, id="stale-only-is-healthy"),
            pytest.param("unknown", False, False, False, True, id="unknown-lag-is-healthy"),
            pytest.param("unknown", False, False, True, False, id="unknown-lag-stale-unchanged"),
            pytest.param("up_to_date", False, True, False, False, id="up-to-date-but-vulnerable"),
            pytest.param("up_to_date", False, True, True, False, id="stale-and-vulnerable"),
            pytest.param("up_to_date", True, False, True, False, id="stale-and-deprecated"),
            pytest.param("patch", False, False, True, False, id="stale-and-behind"),
        ],
    )
    def test_health_percent_ignores_staleness_only(
        self, lag: str, deprecated: bool, vulnerable: bool, stale: bool, healthy: bool
    ) -> None:
        published = _days_ago_iso(800 if stale else 10)
        urgency = svc._compute_urgency(lag, deprecated, vulnerable, stale)
        package = svc.PackageHealth("a", "pypi", "1.0", "1.0", lag, deprecated, vulnerable, published, None, urgency)
        result = svc._build_snapshot({"pypi": {}}, [package])
        assert result.stale == (1 if stale else 0)
        assert result.health_percent == (100.0 if healthy else 0.0)

    async def test_get_snapshot_health_percent_with_mixed_packages(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_text("a==1.0.0\nb==1.0.0\nc==1.0.0\nd==1.0.0\n")
        old, recent = _days_ago_iso(800), _days_ago_iso(10)

        def _pkg(name: str, lag: str, vulnerable: bool, published: str) -> svc.PackageHealth:
            urgency = svc._compute_urgency(lag, False, vulnerable, svc._is_stale(published))
            latest = "1.0.0" if lag == "up_to_date" else "1.0.1"
            return svc.PackageHealth(name, "pypi", "1.0.0", latest, lag, False, vulnerable, published, None, urgency)

        packages = [
            _pkg("stale-current", "up_to_date", False, old),
            _pkg("current-vulnerable", "up_to_date", True, recent),
            _pkg("clean", "up_to_date", False, recent),
            _pkg("stale-behind", "patch", False, old),
        ]
        with patch.object(svc, "_fetch_all_packages", new=AsyncMock(return_value=(packages, 0))):
            result = await svc.get_snapshot(tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10)
        assert result.total == 4
        assert result.stale == 2
        assert result.health_percent == 50.0


class TestCappedFanOut:
    def test_under_limit_returns_all(self) -> None:
        deps = {f"p{i}": "1.0.0" for i in range(5)}
        entries, dropped = svc._capped("npm", deps)
        assert len(entries) == 5
        assert dropped == 0

    def test_over_limit_truncates(self) -> None:
        deps = {f"p{i:04d}": "1.0.0" for i in range(svc._MAX_PACKAGES_PER_ECOSYSTEM + 50)}
        capped, dropped = svc._capped("npm", deps)
        assert len(capped) == svc._MAX_PACKAGES_PER_ECOSYSTEM
        assert dropped == 50
        # Stable (sorted) order, so the same subset is scanned every cycle.
        assert capped[0][0] == "p0000"


class TestHasInactiveClassifier:
    @pytest.mark.parametrize(
        ("classifiers", "expected"),
        [
            pytest.param(["Development Status :: 7 - Inactive"], True, id="inactive-present"),
            pytest.param(["Programming Language :: Python"], False, id="absent"),
            pytest.param("Inactive", False, id="non-list-payload"),
            pytest.param([None, 42, {"a": 1}], False, id="non-string-element-does-not-raise"),
        ],
    )
    def test_has_inactive_classifier(self, classifiers: object, expected: bool) -> None:
        assert svc._has_inactive_classifier(classifiers) is expected


class TestAnnotateVulnerabilities:
    @staticmethod
    def _pkg(name: str) -> svc.PackageHealth:
        return svc.PackageHealth(name, "pypi", "1.0.0", "1.0.0", "up_to_date", False, False, None, None, 0)

    async def test_marks_vulnerable_and_bumps_urgency(self) -> None:
        packages = [self._pkg("a"), self._pkg("b")]
        with patch.object(svc, "_annotate_chunk", new=AsyncMock()) as mock_chunk:
            mock_chunk.side_effect = lambda _client, chunk: chunk[0].__setattr__("vulnerable", True)
            await svc._annotate_vulnerabilities(packages, timeout_seconds=1.0)
        assert packages[0].vulnerable is True

    async def test_skips_packages_without_current_version(self) -> None:
        pkg = svc.PackageHealth("a", "pypi", None, "1.0.0", "unknown", False, False, None, None, 0)
        with patch.object(svc, "_annotate_chunk", new=AsyncMock()) as mock_chunk:
            await svc._annotate_vulnerabilities([pkg], timeout_seconds=1.0)
        mock_chunk.assert_not_called()

    async def test_chunks_oversized_query_list(self) -> None:
        packages = [self._pkg(f"p{i}") for i in range(svc._OSV_BATCH_SIZE + 1)]
        with patch.object(svc, "_annotate_chunk", new=AsyncMock()) as mock_chunk:
            await svc._annotate_vulnerabilities(packages, timeout_seconds=1.0)
        assert mock_chunk.call_count == 2
        assert len(mock_chunk.call_args_list[0].args[1]) == svc._OSV_BATCH_SIZE
        assert len(mock_chunk.call_args_list[1].args[1]) == 1

    async def test_chunk_failure_leaves_packages_unannotated(self) -> None:
        pkg = self._pkg("a")

        class _FailingClient:
            async def post(self, *_args, **_kwargs):
                raise httpx.ConnectError("boom")

        await svc._annotate_chunk(_FailingClient(), [pkg])
        assert pkg.vulnerable is False

    async def test_chunk_marks_vulnerable_from_osv_results(self) -> None:
        pkg = self._pkg("a")

        class _Resp:
            status_code = 200

            @staticmethod
            def json() -> dict:
                return {"results": [{"vulns": [{"id": "GHSA-x"}]}]}

        class _Client:
            async def post(self, *_args, **_kwargs):
                return _Resp()

        await svc._annotate_chunk(_Client(), [pkg])
        assert pkg.vulnerable is True
        assert pkg.urgency == 40


class TestSingleFlightScan:
    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        svc._cache.clear()
        svc._scan_locks.clear()
        yield
        svc._cache.clear()
        svc._scan_locks.clear()

    async def test_concurrent_callers_share_one_scan(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_text("requests==2.31.0\n")
        fake = svc.PackageHealth("requests", "pypi", "2.31.0", "2.31.0", "up_to_date", False, False, None, None, 0)

        async def _slow_fetch(*_args, **_kwargs):
            await asyncio.sleep(0.05)
            return [fake], 0

        with patch.object(svc, "_fetch_all_packages", new=AsyncMock(side_effect=_slow_fetch)) as mock_fetch:
            results = await asyncio.gather(
                *[
                    svc.get_snapshot(tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10)
                    for _ in range(4)
                ]
            )
        mock_fetch.assert_called_once()
        assert all(r.total == 1 for r in results)

    async def test_cache_only_does_not_scan_on_miss(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_text("requests==2.31.0\n")
        with patch.object(svc, "_fetch_all_packages", new=AsyncMock()) as mock_fetch:
            result = await svc.get_snapshot(
                tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10, cache_only=True
            )
        mock_fetch.assert_not_called()
        assert result.total == 0
        assert result.enabled is True

    async def test_cache_only_returns_warm_cache(self, tmp_path: Path) -> None:
        (tmp_path / "requirements.txt").write_text("requests==2.31.0\n")
        fake = svc.PackageHealth("requests", "pypi", "2.31.0", "2.31.0", "up_to_date", False, False, None, None, 0)
        with patch.object(svc, "_fetch_all_packages", new=AsyncMock(return_value=([fake], 0))):
            await svc.get_snapshot(tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10)
        with patch.object(svc, "_fetch_all_packages", new=AsyncMock()) as mock_fetch:
            result = await svc.get_snapshot(
                tmp_path, enabled=True, cache_ttl_minutes=30, registry_timeout_seconds=10, cache_only=True
            )
        mock_fetch.assert_not_called()
        assert result.total == 1


class TestRegistryFetchUrl:
    async def test_scoped_npm_name_keeps_slash_and_at(self) -> None:
        captured: list[str] = []

        class _Resp:
            status_code = 404

        class _Client:
            async def get(self, url: str):
                captured.append(url)
                return _Resp()

        await svc._fetch_registry_json(_Client(), svc._NPM_REGISTRY_URL, "@scope/pkg")
        assert captured == ["https://registry.npmjs.org/@scope/pkg"]

    async def test_hostile_name_cannot_reshape_url(self) -> None:
        captured: list[str] = []

        class _Resp:
            status_code = 404

        class _Client:
            async def get(self, url: str):
                captured.append(url)
                return _Resp()

        await svc._fetch_registry_json(_Client(), svc._PYPI_REGISTRY_URL, "evil?x=1#frag")
        assert "?" not in captured[0].removeprefix("https://pypi.org/pypi/")
        assert "#" not in captured[0]
