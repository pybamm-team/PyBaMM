"""The contract suite: every registered model, held to every check.

Contributors write none of this. Adding a model folder with a manifest adds a
column to this matrix automatically, and adding a check to
:data:`pybamm_model_zoo.testing.contract.CHECKS` adds a row.
"""

import re

import pytest
import yaml

import pybamm_model_zoo as zoo
from pybamm_model_zoo import _docs, _paths
from pybamm_model_zoo._registry import MANIFEST_NAME, ModelEntry, Registry
from pybamm_model_zoo.testing import contract

# An externally-registered model is held only to the portable rules: it is not
# wired into this package and does not live in this repository.
IN_TREE_SCOPES = (contract.MODEL, contract.PACKAGING, contract.REPO)
EXTERNAL_SCOPES = (contract.MODEL,)


def contract_cases():
    return [
        pytest.param(
            entry,
            check,
            id=f"{entry.slug}-{check.name}",
            marks=pytest.mark.zoo_model(entry.slug),
        )
        for entry in zoo.all_entries()
        for check in contract.checks_in_scope(
            *(EXTERNAL_SCOPES if entry.external else IN_TREE_SCOPES)
        )
    ]


@pytest.mark.parametrize(("entry", "check"), contract_cases())
def test_contract(entry, check):
    if check.waivable and check.name in entry.tests.skip_contract:
        # A reviewed, per-check escape hatch, visible in the manifest diff. An
        # unwaivable check runs anyway: it is what reports the bad waiver.
        pytest.skip(f"{entry.slug}: '{check.name}' waived by {entry.manifest_path}")
    if entry.error is not None and check.name != "manifest":
        # Nothing else has inputs to check, so 'manifest' carries the one failure.
        pytest.skip(f"{entry.slug}: manifest did not parse")
    if check.needs_model and (missing := entry.missing_dependencies()):
        pytest.skip(
            f"{entry.slug}: extra '{entry.extra}' is not installed (missing {missing})"
        )
    check.run(entry)


class TestContractItself:
    def test_at_least_one_model_is_registered(self):
        assert zoo.list_models(), (
            "the registry is empty, so the contract suite would vacuously pass"
        )

    def test_every_check_is_well_formed(self):
        assert contract.CHECKS, "the contract is empty"
        for name, check in contract.CHECKS.items():
            assert check.name == name
            assert check.scope in IN_TREE_SCOPES, f"{name}: unknown scope"
            assert check.run.__doc__, (
                f"{name}: needs a docstring saying what it asserts"
            )


WAIVER_MANIFEST = """
[model]
slug = {slug}
name = "AModel"
title = "A title"
summary = "A summary."
class = "pybamm_model_zoo.a_model:AModel"
tier = "core"
added = "2026-01-01"
license = "BSD-3-Clause"

[[model.maintainers]]
name = "A. Author"
github = "ahandle"

[model.citation]
key = "Author2026"

[model.tests]
skip_contract = [{waived}]
"""


class TestTheManifestCheckCannotBeWaived:
    """``waivable=False``, held where the waiver is read rather than inside it.

    ``_check_tests_block`` is what rejects an unwaivable waiver, and it runs
    *inside* ``check_manifest`` -- so a waiver that switched the check off would
    take its own enforcement with it.
    """

    def entry(self, tmp_path, *, slug='"a_model"', waived='"manifest"'):
        folder = tmp_path / "a_model"
        folder.mkdir()
        (folder / MANIFEST_NAME).write_text(
            WAIVER_MANIFEST.format(slug=slug, waived=waived), encoding="utf-8"
        )
        return Registry([tmp_path]).by_slug("a_model")

    def run(self, entry, name):
        """One check, with a skip surfaced as a failure rather than swallowed.

        ``Skipped`` is a ``BaseException``, so an unfixed waiver would otherwise
        skip its way straight out of ``pytest.raises`` and pass.
        """
        try:
            test_contract(entry, contract.CHECKS[name])
        except pytest.skip.Exception as skipped:
            pytest.fail(f"'{name}' was skipped rather than run: {skipped}")

    def test_a_valid_manifest_waiving_it_is_rejected(self, tmp_path):
        entry = self.entry(tmp_path)
        assert entry.error is None
        with pytest.raises(AssertionError, match=r"\['manifest'\] cannot be waived"):
            self.run(entry, "manifest")

    def test_a_broken_manifest_waiving_it_is_still_reported(self, tmp_path):
        """The waiver is read from the very manifest that failed to parse."""
        entry = self.entry(tmp_path, slug="3")
        assert entry.error is not None
        with pytest.raises(AssertionError, match=r"\[model\].slug must be a non-empty"):
            self.run(entry, "manifest")

    def test_a_broken_manifest_waiving_it_does_not_run_green(self, tmp_path):
        """It declares no tier, so every run keeps it -- and must see one failure."""
        entry = self.entry(tmp_path, slug="3")
        assert entry.in_tier("core")
        failed = []
        for check in contract.checks_in_scope(*IN_TREE_SCOPES):
            try:
                test_contract(entry, check)
            except pytest.skip.Exception:
                continue
            except AssertionError:
                failed.append(check.name)
        assert failed == ["manifest"], "a broken manifest contributed no failure"

    def test_a_waivable_check_is_still_waived(self, tmp_path):
        entry = self.entry(tmp_path, waived='"solve"')
        with pytest.raises(pytest.skip.Exception, match=r"'solve' waived by"):
            test_contract(entry, contract.CHECKS["solve"])


class TestInTreeLicense:
    """In-tree models share the zoo's BSD-3-Clause license; collections do not."""

    def test_another_license_is_rejected_in_tree(self, tmp_path):
        entry = ModelEntry(
            slug="a_model",
            name="AModel",
            path=tmp_path,
            raw={"model": {"license": "MIT"}},
        )
        with pytest.raises(AssertionError, match=r"must be licensed 'BSD-3-Clause'"):
            contract.check_license(entry)

    def test_it_cannot_be_waived(self):
        assert not contract.CHECKS["license"].waivable


class TestModelExtras:
    """The zoo's extras, which no per-model check sees all of."""

    def test_every_model_extra_belongs_to_a_model(self):
        """A renamed or removed model would otherwise leave an extra behind."""
        extras = set(contract.zoo_extras()) - {"zoo-all"}
        models = {entry.extra for entry in zoo.all_entries() if not entry.external}
        assert not extras - models, f"no model owns {sorted(extras - models)}"

    def test_zoo_all_installs_only_model_extras(self):
        extras = contract.zoo_extras()
        assert contract.aggregated_extras(extras) <= set(extras) - {"zoo-all"}


class TestDocsHookWatchesWhatItRegenerates:
    """The pre-commit hook's `files:` pattern, against the generator's real I/O.

    The pattern went stale once already by naming `scripts/generate.py` while the
    rendering lived in `_docs`, so it is derived from the files rather than
    listed by hand.
    """

    HOOK = "model-zoo-docs"

    @pytest.fixture
    def pattern(self):
        config = yaml.safe_load(
            (_paths.REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
        )
        hooks = [
            hook
            for repo in config["repos"]
            for hook in repo["hooks"]
            if hook["id"] == self.HOOK
        ]
        assert len(hooks) == 1, f"expected exactly one '{self.HOOK}' hook"
        return re.compile(hooks[0]["files"])

    def watched(self, pattern, path):
        return bool(pattern.match(path.relative_to(_paths.REPO_ROOT).as_posix()))

    def test_it_watches_everything_the_generator_writes(self, pattern):
        for path in _docs.all_files(zoo.all_entries()):
            assert self.watched(pattern, path), f"{path} is regenerated but unwatched"

    def test_it_watches_everything_the_generator_reads(self, pattern):
        sources = [
            _paths.ZOO_ROOT / "scripts" / "generate.py",
            _paths.STATUS_FILE,
            *_paths.PACKAGE_ROOT.rglob("*.py"),
            *_paths.PACKAGE_ROOT.glob(f"*/{MANIFEST_NAME}"),
            *_paths.PACKAGE_ROOT.glob("*/README.md"),
        ]
        for path in sources:
            assert self.watched(pattern, path), (
                f"{path} feeds the docs but is unwatched"
            )


class TestGeneratedFiles:
    """The index page and the absence of leftovers, which no per-model check sees."""

    def test_docs_and_badges_are_current(self):
        files = _docs.all_files(zoo.all_entries())
        outdated = [
            path
            for path, content in files.items()
            if not path.is_file() or path.read_text(encoding="utf-8") != content
        ]
        assert not outdated + _docs.stale(files), (
            "out of date, run `nox -s zoo-docs`: "
            f"{sorted(str(path) for path in outdated + _docs.stale(files))}"
        )


class TestExamplesSection:
    """A model's examples are shown on its page, not only in the repository."""

    @staticmethod
    def example_scripts(entry: ModelEntry) -> list:
        folder = entry.path / "examples"
        if not folder.is_dir():
            return []
        return sorted(
            path for path in folder.glob("*.py") if path.name != "__init__.py"
        )

    def test_every_example_script_is_shown_on_its_page(self):
        for entry in zoo.all_entries():
            if entry.external:
                continue
            page = _docs.model_page(entry)
            for script in self.example_scripts(entry):
                assert f"examples/{script.name}" in page, (
                    f"{entry.slug}: {script.name} is not on the model page"
                )
                source = script.read_text(encoding="utf-8").rstrip()
                assert source in page, (
                    f"{entry.slug}: the code of {script.name} is not on the model page"
                )

    def test_a_model_without_examples_has_no_empty_section(self):
        for entry in zoo.all_entries():
            if entry.external or self.example_scripts(entry):
                continue
            assert "## Examples" not in _docs.model_page(entry)

    def test_the_example_summary_is_the_first_paragraph_of_the_docstring(self):
        for entry in zoo.all_entries():
            if entry.external:
                continue
            page = _docs.model_page(entry)
            for script in self.example_scripts(entry):
                summary = _docs._summary(script)
                if summary:
                    assert summary in page, (
                        f"{entry.slug}: the summary of {script.name} is missing"
                    )


class TestExamplesSectionEdges:
    """What happens to a script with no docstring, or one with several paragraphs."""

    @staticmethod
    def entry(tmp_path, slug="demo"):
        folder = tmp_path / slug
        (folder / "examples").mkdir(parents=True)
        return ModelEntry(slug=slug, name=slug, path=folder)

    def test_a_script_without_a_docstring_still_shows_its_code(self, tmp_path):
        entry = self.entry(tmp_path)
        script = entry.path / "examples" / "plain.py"
        script.write_text("print('hello')\n", encoding="utf-8")
        page = _docs.model_page(entry)
        assert "examples/plain.py" in page
        assert "print('hello')" in page

    def test_only_the_first_docstring_paragraph_is_the_summary(self, tmp_path):
        entry = self.entry(tmp_path)
        script = entry.path / "examples" / "two.py"
        script.write_text(
            '"""First paragraph.\n\nSecond paragraph.\n"""\nprint(1)\n',
            encoding="utf-8",
        )
        assert _docs._summary(script) == "First paragraph."
        prose, _, code = _docs.examples_section(entry).partition("```python")
        assert "First paragraph." in prose
        assert "Second paragraph." not in prose
        # the whole docstring is still part of the code that is shown
        assert "Second paragraph." in code

    def test_a_folder_without_scripts_gets_no_section(self, tmp_path):
        entry = self.entry(tmp_path)
        assert _docs.examples_section(entry) == ""
