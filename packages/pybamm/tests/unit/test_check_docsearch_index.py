import datetime
import importlib.util
import re
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[4]
SCRIPT = ROOT / ".github" / "scripts" / "check_docsearch_index.py"
spec = importlib.util.spec_from_file_location("check_docsearch_index", SCRIPT)
check_docsearch_index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_docsearch_index)

RELEASED = datetime.datetime(2026, 12, 8, tzinfo=datetime.UTC)


def serve(monkeypatch, release, versions):
    """Answer the script's PyPI and Algolia requests, recording the Algolia one."""
    requests = []

    def fetch_json(request):
        if request == check_docsearch_index.PYPI_URL:
            uploads = ["2020-01-02T03:04:05.000000Z", "2020-01-01T00:00:00.000000Z"]
            return {
                "info": {"version": release},
                "urls": [{"upload_time_iso_8601": upload} for upload in uploads],
            }
        requests.append(request)
        return {"hits": [{"version": version} for version in versions]}

    monkeypatch.setattr(check_docsearch_index, "fetch_json", fetch_json)
    return requests


class TestCheckDocsearchIndex:
    def test_reads_the_settings_the_docs_config_assigns(self):
        settings = check_docsearch_index.docsearch_settings()

        assert set(settings) == set(check_docsearch_index.SETTING_NAMES)
        assert all(settings.values())

    def test_crawler_settings_fill_the_index_the_docs_search(self):
        settings = check_docsearch_index.docsearch_settings()
        crawler = (ROOT / check_docsearch_index.CRAWLER_SETTINGS).read_text()

        assert f'indexName: "{settings["docsearch_index_name"]}"' in crawler
        assert f'appId: "{settings["docsearch_app_id"]}"' in crawler
        # The crawler's key can write to the index
        assert not re.search(r"^\s*apiKey:", crawler, re.MULTILINE)

    def test_reports_settings_the_config_does_not_assign(self, tmp_path):
        config = tmp_path / "conf.py"
        config.write_text('docsearch_app_id = "APP"\ndocsearch_api_key = None\n')

        with pytest.raises(
            check_docsearch_index.CheckFailed,
            match=r"docsearch_api_key, docsearch_index_name$",
        ):
            check_docsearch_index.docsearch_settings(config)

    def test_index_with_the_latest_release_is_up_to_date(self):
        up_to_date, report = check_docsearch_index.check(
            "26.12.0.0", RELEASED, {"26.12.0.0"}, RELEASED + datetime.timedelta(30)
        )

        assert up_to_date
        assert "26.12.0.0" in report

    def test_index_has_a_grace_period_after_a_release(self):
        up_to_date, report = check_docsearch_index.check(
            "26.12.0.0", RELEASED, {"26.9.0.0"}, RELEASED + datetime.timedelta(1)
        )

        assert up_to_date
        assert "until 2026-12-11" in report

    @pytest.mark.parametrize(
        ("versions", "expected"),
        [
            ({"26.9.0.0"}, "holds PyBaMM 26.9.0.0."),
            ({None}, "not using `docs/algolia_crawler.js`"),
            ({"26.9.0.0", None}, "holds PyBaMM 26.9.0.0 and records with no version"),
            (set(), "holds no records."),
        ],
    )
    def test_index_behind_after_the_grace_period_is_stale(self, versions, expected):
        up_to_date, report = check_docsearch_index.check(
            "26.12.0.0", RELEASED, versions, RELEASED + datetime.timedelta(4)
        )

        assert not up_to_date
        assert "PyBaMM 26.12.0.0 came out on 2026-12-08" in report
        assert expected in report

    def test_main_queries_the_configured_index(self, monkeypatch, capsys):
        requests = serve(monkeypatch, "26.12.0.0", ["26.12.0.0"])
        settings = check_docsearch_index.docsearch_settings()

        assert check_docsearch_index.main() == 0
        assert "holds the docs of PyBaMM 26.12.0.0" in capsys.readouterr().out
        (request,) = requests
        assert request.full_url == (
            f"https://{settings['docsearch_app_id']}-dsn.algolia.net/1/indexes/"
            f"{settings['docsearch_index_name']}/query"
        )
        assert (
            request.get_header("X-algolia-api-key") == (settings["docsearch_api_key"])
        )

    @pytest.mark.parametrize(
        ("versions", "status"),
        [([["26.12.0.0"]], 0), ([["26.9.0.0"]], 1), ([[]], 1)],
    )
    def test_main_reads_versions_stored_as_lists(
        self, monkeypatch, capsys, versions, status
    ):
        serve(monkeypatch, "26.12.0.0", versions)

        assert check_docsearch_index.main() == status

    def test_main_fails_on_records_with_an_empty_version(self, monkeypatch, capsys):
        serve(monkeypatch, "26.12.0.0", ["", ""])

        assert check_docsearch_index.main() == 1
        report = capsys.readouterr().out
        assert "holds records with no version" in report
        # The release date is its first file's upload
        assert "came out on 2020-01-01" in report

    def test_main_reports_a_failed_request(self, monkeypatch, capsys):
        def refuse(request, timeout):
            raise urllib.error.URLError("connection refused")

        monkeypatch.setattr(urllib.request, "urlopen", refuse)

        assert check_docsearch_index.main() == 1
        report = capsys.readouterr().out
        assert report.startswith("The check could not compare")
        assert "pypi.org" in report
        assert "connection refused" in report

    @pytest.mark.parametrize(
        "response",
        [{"info": {"version": "26.12.0.0"}, "urls": []}, {"message": "Not Found"}],
    )
    def test_main_reports_a_release_without_files(self, monkeypatch, capsys, response):
        monkeypatch.setattr(
            check_docsearch_index, "fetch_json", lambda request: response
        )

        assert check_docsearch_index.main() == 1
        assert "lists no version or files" in capsys.readouterr().out

    def test_main_reports_an_index_that_returns_no_hits(self, monkeypatch, capsys):
        serve(monkeypatch, "26.12.0.0", [])
        served = check_docsearch_index.fetch_json

        def refuse_search(request):
            if request == check_docsearch_index.PYPI_URL:
                return served(request)
            return {"message": "Invalid API key"}

        monkeypatch.setattr(check_docsearch_index, "fetch_json", refuse_search)

        assert check_docsearch_index.main() == 1
        assert "returned no hits" in capsys.readouterr().out
