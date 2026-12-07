import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[4] / ".github" / "scripts" / "check_comment_slop.py"
spec = importlib.util.spec_from_file_location("check_comment_slop", SCRIPT)
check_comment_slop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_comment_slop)

SHORT = "Fixed a small thing in the solver."
LONG = " ".join(["word"] * 41) + "."


def git(cwd, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    git(tmp_path, "init", "-q")
    (tmp_path / "changelog.d").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path


class TestCheckFragment:
    def test_accepts_short_single_line(self, tmp_path):
        path = tmp_path / "changelog.d" / "1234.bugfix.md"
        path.parent.mkdir()
        path.write_text(SHORT + "\n")

        assert check_comment_slop.check_fragment(str(path), "1234") == []

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            (LONG, "[verbose]"),
            (f"{SHORT}\n- A detail.\n", "1234.<type>.1.md"),
            (f"{SHORT}\nA second line.\n", "multi-line"),
        ],
    )
    def test_reports_invalid_fragments(self, tmp_path, text, message):
        path = tmp_path / "1234.bugfix.md"
        path.write_text(text)

        rows = check_comment_slop.check_fragment(str(path), "1234")

        assert any(message in row for row in rows)


class TestCheckFragments:
    def test_checks_only_changed_fragments(self, repo, capsys):
        old = repo / "changelog.d" / "1200.bugfix.md"
        old.write_text(LONG)
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "old")
        new = repo / "changelog.d" / "1234.bugfix.md"
        new.write_text(LONG)
        paths = ["changelog.d/1200.bugfix.md", "changelog.d/1234.bugfix.md"]

        assert check_comment_slop.check_fragments(paths, "HEAD", False) == 1
        err = capsys.readouterr().err
        assert "1234.bugfix.md" in err
        assert "1200.bugfix.md" not in err

    def test_ignores_other_markdown(self, repo):
        (repo / "changelog.d" / "README.md").write_text(LONG)
        (repo / "notes.md").write_text(LONG)
        paths = ["changelog.d/README.md", "notes.md"]

        assert check_comment_slop.check_fragments(paths, "HEAD", False) == 0
