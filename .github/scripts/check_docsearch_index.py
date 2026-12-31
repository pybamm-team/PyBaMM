"""Check that the DocSearch index holds the docs of the latest PyBaMM release.

Algolia's crawler fills the index on its own schedule, so when it stops, search keeps
serving old docs and no build fails. Exits 1, printing a report, once the index is
more than `GRACE` behind the latest release on PyPI, or if the check cannot run.
"""

from __future__ import annotations

import ast
import datetime
import json
import urllib.request
from pathlib import Path

DOCS_CONFIG = Path(__file__).parents[2] / "docs" / "conf.py"
CRAWLER_SETTINGS = "docs/algolia_crawler.js"
PYPI_URL = "https://pypi.org/pypi/pybamm/json"
SETTING_NAMES = ("docsearch_app_id", "docsearch_api_key", "docsearch_index_name")
# The crawler runs daily, and Read the Docs builds a release's docs within hours
GRACE = datetime.timedelta(days=3)


class CheckFailed(Exception):
    """The check could not find the latest release or the versions in the index."""


def fetch_json(request: urllib.request.Request | str) -> dict:
    """Return the decoded JSON body of an HTTP request.

    Parameters
    ----------
    request : urllib.request.Request or str
        The request, or the URL to get.

    Returns
    -------
    dict
        The response body.

    Raises
    ------
    CheckFailed
        If the request fails or its body is not JSON.
    """
    url = getattr(request, "full_url", request)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            return json.load(response)
    except (OSError, ValueError) as error:
        raise CheckFailed(f"{url}: {error}") from error


def docsearch_settings(path: Path = DOCS_CONFIG) -> dict[str, str]:
    """Return the DocSearch settings that the docs configuration assigns.

    Parameters
    ----------
    path : pathlib.Path
        The Sphinx configuration file.

    Returns
    -------
    dict[str, str]
        The app ID, search API key and index name, keyed by their names in `path`.

    Raises
    ------
    CheckFailed
        If `path` does not assign each of them a string.
    """
    settings = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in SETTING_NAMES:
                settings[target.id] = node.value.value
    missing = [
        name for name in SETTING_NAMES if not isinstance(settings.get(name), str)
    ]
    if missing:
        raise CheckFailed(f"{path}: no string assigned to {', '.join(missing)}")
    return settings


def latest_release() -> tuple[str, datetime.datetime]:
    """Return the latest PyBaMM release on PyPI and when it was uploaded.

    Returns
    -------
    tuple[str, datetime.datetime]
        The version, and the upload time of its first file.

    Raises
    ------
    CheckFailed
        If PyPI does not list the release's version and files.
    """
    project = fetch_json(PYPI_URL)
    try:
        version = project["info"]["version"]
        released = min(
            datetime.datetime.fromisoformat(file["upload_time_iso_8601"])
            for file in project["urls"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise CheckFailed(f"{PYPI_URL} lists no version or files: {error!r}") from error
    return version, released


def indexed_versions(settings: dict[str, str]) -> set[str | None]:
    """Return the docs versions recorded in a sample of the index's records.

    Parameters
    ----------
    settings : dict[str, str]
        The DocSearch settings, as `docsearch_settings` returns them.

    Returns
    -------
    set[str | None]
        The versions found, with `None` for records that carry no version.

    Raises
    ------
    CheckFailed
        If the index cannot be searched.
    """
    app_id = settings["docsearch_app_id"]
    query = {
        "query": "",
        "hitsPerPage": 100,
        "attributesToRetrieve": ["version"],
        "attributesToHighlight": [],
        "attributesToSnippet": [],
    }
    request = urllib.request.Request(
        f"https://{app_id}-dsn.algolia.net/1/indexes/"
        f"{settings['docsearch_index_name']}/query",
        data=json.dumps(query).encode(),
        headers={
            "X-Algolia-Application-Id": app_id,
            "X-Algolia-API-Key": settings["docsearch_api_key"],
            "Content-Type": "application/json",
        },
    )
    hits = fetch_json(request).get("hits")
    if not isinstance(hits, list):
        raise CheckFailed(f"{request.full_url} returned no hits")
    versions = set()
    for hit in hits:
        # DocSearch may store the docsearch:version meta tag as a list
        value = hit.get("version")
        versions.update(value or [None] if isinstance(value, list) else [value])
    return {version or None for version in versions}


def check(
    release: str,
    released: datetime.datetime,
    versions: set[str | None],
    now: datetime.datetime,
) -> tuple[bool, str]:
    """Compare the versions in the index with the latest release.

    Parameters
    ----------
    release : str
        The latest release.
    released : datetime.datetime
        When it was uploaded.
    versions : set[str | None]
        The versions in the index, as `indexed_versions` returns them.
    now : datetime.datetime
        The time of the check.

    Returns
    -------
    tuple[bool, str]
        Whether the index is up to date or within `GRACE` of the release, and a report.
    """
    if release in versions:
        return True, f"The DocSearch index holds the docs of PyBaMM {release}."
    deadline = released + GRACE
    if now < deadline:
        return True, (
            f"PyBaMM {release} came out on {released:%Y-%m-%d}; the DocSearch index "
            f"has until {deadline:%Y-%m-%d} to catch up."
        )
    found = [f"PyBaMM {version}" for version in sorted(versions - {None})]
    if None in versions:
        found.append(
            f"records with no version, so the crawler is not using `{CRAWLER_SETTINGS}`"
        )
    holds = " and ".join(found) or "no records"
    return False, (
        f"The DocSearch index is behind: PyBaMM {release} came out on "
        f"{released:%Y-%m-%d}, but the index holds {holds}.\n\n"
        "Algolia's crawler fills the index, with the settings in "
        f"`{CRAWLER_SETTINGS}`. Check the crawler's status in the Algolia dashboard, "
        "and approve any crawl its safety check has blocked."
    )


def main() -> int:
    """Print how the index compares with the latest release.

    Returns
    -------
    int
        0 if the index is up to date or within `GRACE` of the release, otherwise 1.
    """
    try:
        release, released = latest_release()
        versions = indexed_versions(docsearch_settings())
    except CheckFailed as error:
        print(
            "The check could not compare the DocSearch index with the latest release: "
            f"{error}"
        )
        return 1
    up_to_date, report = check(
        release, released, versions, datetime.datetime.now(datetime.UTC)
    )
    print(report)
    return 0 if up_to_date else 1


if __name__ == "__main__":
    raise SystemExit(main())
