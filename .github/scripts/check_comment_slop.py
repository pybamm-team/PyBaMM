"""Report comment slop on the paths pre-commit hands over.

At a commit that is the staged files, compared against `HEAD`. On a pull
request every tracked file matches `HEAD` in CI's clean checkout, so the
comparison is made against the base ref instead; an unresolvable base ref fails
rather than passing having scanned nothing.

Changelog fragments are checked as the `CHANGELOG.md` entries towncrier will
build from them, so comment-slop's changelog convention holds in the pull
request that adds an entry rather than first failing at release.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import comment_slop

# comment-slop runs `git` from each file's own directory, where an inherited
# GIT_DIR makes that the work tree and the narrowing to changed lines fails.
GIT_LOCATION_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CEILING_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_PREFIX",
)
FRAGMENT = re.compile(r"(?:^|/)changelog\.d/(?P<number>\d+)\.[a-z]+(?:\.\d+)?\.md$")
PR_LINK = "([#{0}](https://github.com/pybamm-team/PyBaMM/pull/{0}))"
BULLET = re.compile(r"^\s*[-*+]\s")


def resolves(ref: str) -> bool:
    """Whether `ref` names a commit in this checkout."""
    return (
        subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def check_fragment(path: str, number: str) -> list[str]:
    """Return the report rows for one changelog fragment.

    Parameters
    ----------
    path : str
        The fragment file.
    number : str
        The pull request number the fragment is named after.

    Returns
    -------
    list[str]
        One row per problem, empty if the fragment is valid.
    """
    lines = [
        line for line in Path(path).read_text(encoding="utf-8").splitlines() if line
    ]
    if not lines:
        return []
    rows = []
    if any(BULLET.match(line) for line in lines[1:]):
        rows.append(
            "  sub-bullets: give each its own fragment, "
            f"{number}.<type>.1.md, {number}.<type>.2.md, ..."
        )
    elif len(lines) > 1:
        rows.append("  multi-line: keep the entry on one line")
    entry = f"- {' '.join(lines)} {PR_LINK.format(number)}"
    findings = comment_slop.analyze(entry, "CHANGELOG.md")
    rows.extend(comment_slop.report(path, findings).splitlines()[1:])
    return rows


def changed(paths: list[str], ref: str) -> set[str]:
    """Return the paths among `paths` that differ from `ref` or are untracked.

    Parameters
    ----------
    paths : list[str]
        Paths relative to the working directory.
    ref : str
        The git ref to compare with.

    Returns
    -------
    set[str]
        The changed paths, with forward slashes.
    """
    out = set()
    for command in (
        ["diff", "--name-only", "--relative", ref],
        ["ls-files", "--others", "--exclude-standard"],
    ):
        result = subprocess.run(
            ["git", *command, "--", *paths],
            capture_output=True,
            text=True,
            check=True,
        )
        out.update(result.stdout.splitlines())
    return out


def check_fragments(paths: list[str], ref: str) -> int:
    """Check the changelog fragments among `paths` that changed since `ref`.

    Parameters
    ----------
    paths : list[str]
        The paths pre-commit hands over, relative to the working directory.
    ref : str
        The git ref to compare with.

    Returns
    -------
    int
        0 if every changed fragment is valid, else 1.
    """
    numbers = {
        Path(path).as_posix(): match["number"]
        for path in paths
        if (match := FRAGMENT.search(Path(path).as_posix()))
    }
    if not numbers:
        return 0
    failed = False
    for path in sorted(changed(list(numbers), ref) & numbers.keys()):
        rows = check_fragment(path, numbers[path])
        if rows:
            failed = True
            print(f"comment-slop: {path}", *rows, sep="\n", file=sys.stderr)
    if failed:
        print(comment_slop.CHANGELOG_CONVENTION, file=sys.stderr)
    return int(failed)


def main() -> int:
    paths = sys.argv[1:]
    if not paths:
        return 0
    for var in GIT_LOCATION_VARS:
        os.environ.pop(var, None)
    base = os.environ.get("GITHUB_BASE_REF")
    if not base:
        return max(comment_slop.main(paths), check_fragments(paths, "HEAD"))
    ref = f"origin/{base}"
    if not resolves(ref):
        print(
            f"comment-slop: cannot resolve {ref}. The checkout needs "
            "`fetch-depth: 0` for the base ref to exist.",
            file=sys.stderr,
        )
        return 1
    return max(comment_slop.main(["--since", ref, *paths]), check_fragments(paths, ref))


if __name__ == "__main__":
    sys.exit(main())
