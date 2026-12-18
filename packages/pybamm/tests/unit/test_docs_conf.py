import importlib.metadata
import re
import runpy
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

DOCS_DIRECTORY = Path(__file__).parents[4] / "docs"
LLMS_TXT = DOCS_DIRECTORY / "_extra" / "llms.txt"


def run_docs_config(monkeypatch, **environment):
    monkeypatch.chdir(DOCS_DIRECTORY)
    for name in ("READTHEDOCS_GIT_COMMIT_HASH", "READTHEDOCS_GIT_IDENTIFIER"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    return runpy.run_path("conf.py")


class TestDocsConfig:
    def test_learn_menu_groups_and_versioned_examples(self, monkeypatch):
        jinja2 = pytest.importorskip("jinja2")
        bs4 = pytest.importorskip("bs4")
        config = run_docs_config(monkeypatch)
        template = jinja2.Environment(
            loader=jinja2.FileSystemLoader(DOCS_DIRECTORY / "_templates"),
            autoescape=True,
        ).get_template("site-header.html")
        html = template.render(
            **config["html_context"],
            pagename="source/examples/index",
            root_doc="index",
            pathto=lambda path, resource=False: (
                f"../../{path}" + ("" if resource else ".html")
            ),
        )
        header = bs4.BeautifulSoup(html, "html.parser")
        groups = header.select(".grouped-links [role=group]")

        assert [group["aria-label"] for group in groups] == [
            "Get started",
            "Battery modelling",
            "Resources",
        ]
        assert [len(group.select("a")) for group in groups] == [3, 3, 3]
        assert groups[0].select_one("a[aria-current=page]")["href"] == (
            "../../source/examples/index.html"
        )
        assert [link["href"] for link in groups[1].select("a")] == [
            "https://pybamm.org/battery-modelling/",
            "https://pybamm.org/battery-modelling/dfn/",
            "https://pybamm.org/battery-modelling/parameter-sets/",
        ]
        assert (
            header.find("a", string="Contact")["href"]
            == "https://pybamm.org/community/"
        )

    @pytest.mark.parametrize(
        ("environment", "expected_ref"),
        [({"READTHEDOCS_GIT_COMMIT_HASH": "0123abcd"}, "0123abcd"), ({}, "main")],
    )
    def test_notebook_links_pin_the_built_commit(
        self, monkeypatch, environment, expected_ref
    ):
        config = run_docs_config(monkeypatch, **environment)
        context = config["html_context"]

        expected_url = f"https://github.com/pybamm-team/PyBaMM/blob/{expected_ref}/docs"
        expected_colab_url = expected_url.replace("github.com", "githubtocolab.com")
        assert context["github_notebooks_url"] == expected_url
        assert context["colab_notebooks_url"] == expected_colab_url
        colab_link, _ = config["extlinks"]["colab"]
        assert colab_link % "a.ipynb" == f"{expected_colab_url}/a.ipynb"
        analytics = dict(config["html_js_files"])["analytics.js"]
        assert analytics["data-colab-url"] == f"{expected_colab_url}/"

    def test_release_build_takes_its_version_from_the_tag(self, monkeypatch):
        config = run_docs_config(
            monkeypatch, READTHEDOCS_GIT_IDENTIFIER="pybamm-v26.12.0.0"
        )

        assert config["version"] == "26.12.0.0"
        assert config["html_context"]["docs_version"] == "26.12.0.0"

    @pytest.mark.parametrize("branch", ["main", "pybamm-v26.12.x"])
    def test_branch_build_keeps_the_installed_version(self, monkeypatch, branch):
        config = run_docs_config(monkeypatch, READTHEDOCS_GIT_IDENTIFIER=branch)

        assert config["version"] == importlib.metadata.version("pybamm")

    @pytest.mark.parametrize(
        ("installed", "title", "docs_version"),
        [
            ("26.12.0.0", "PyBaMM v26.12.0.0 Manual", "26.12.0.0"),
            ("26.12.0.1.dev41+g6b84827", "PyBaMM dev Manual", "dev"),
        ],
    )
    def test_title_names_a_release_or_dev(
        self, monkeypatch, installed, title, docs_version
    ):
        metadata_version = importlib.metadata.version
        monkeypatch.setattr(
            importlib.metadata,
            "version",
            lambda name: installed if name == "pybamm" else metadata_version(name),
        )

        config = run_docs_config(monkeypatch)

        assert config["html_title"] == title
        assert config["html_context"]["docs_version"] == docs_version

    def test_pip_output_is_removed_and_other_output_kept(self, monkeypatch):
        without_pip_output = run_docs_config(monkeypatch)["without_pip_output"]
        outputs = [
            {
                "output_type": "stream",
                "name": "stdout",
                "text": [
                    "Note: you may need to restart the kernel to use updated packages.\n"
                ],
            },
            {
                "output_type": "stream",
                "name": "stderr",
                "text": [
                    "\x1b[1m[\x1b[0m\x1b[34;49mnotice\x1b[0m\x1b[1;39;49m]\x1b[0m A new release\n",
                    "WARNING: jaxlib has no CUDA support\n",
                ],
            },
            {"output_type": "display_data", "data": {"text/plain": ["<Figure>"]}},
        ]

        assert without_pip_output(outputs) == [
            {
                "output_type": "stream",
                "name": "stderr",
                "text": "WARNING: jaxlib has no CUDA support\n",
            },
            outputs[2],
        ]

    @pytest.mark.parametrize(
        ("output_format", "excluded"), [("latex", True), ("html", False)]
    )
    def test_latex_build_leaves_out_the_examples(
        self, monkeypatch, output_format, excluded
    ):
        config = run_docs_config(monkeypatch)
        app = SimpleNamespace(
            builder=SimpleNamespace(format=output_format),
            config=SimpleNamespace(exclude_patterns=["_build"]),
        )

        config["leave_out_of_latex"](app)

        assert ("source/examples/*" in app.config.exclude_patterns) is excluded

    @pytest.mark.parametrize(
        ("pagename", "show_prev_next", "linked"),
        [
            ("tutorial-2", True, {"prev", "next"}),
            ("tutorial-1", True, {"next"}),
            ("tutorial-9", True, {"prev"}),
            ("source/user_guide/index", None, {"prev", "next"}),
        ],
    )
    def test_only_tutorials_link_to_their_neighbours(
        self, monkeypatch, pagename, show_prev_next, linked
    ):
        config = run_docs_config(monkeypatch)
        tutorial = config["tutorials"]
        pagename = pagename.replace("tutorial-", tutorial)
        relations = {
            f"{tutorial}1": ["examples", "source/examples/index", f"{tutorial}2"],
            f"{tutorial}2": ["examples", f"{tutorial}1", f"{tutorial}9"],
            f"{tutorial}9": ["examples", f"{tutorial}2", "source/examples/models/DFN"],
            "source/user_guide/index": [None, "index", "source/user_guide/next"],
        }
        app = SimpleNamespace(env=SimpleNamespace(collect_relations=lambda: relations))
        neighbours = {"prev": {"link": "a.html"}, "next": {"link": "b.html"}}
        context = dict(neighbours)

        config["link_tutorials_in_order"](app, pagename, "page.html", context, None)

        assert context.get("theme_show_prev_next") is show_prev_next
        assert {key for key in neighbours if context[key]} == linked

    def test_jinja_pages_keep_version_ranges_unescaped(self, monkeypatch):
        pytest.importorskip("jinja2")
        rstjinja = run_docs_config(monkeypatch)["rstjinja"]
        source = [
            "{% for package in required_packages %}{{ package.versions }} {% endfor %}"
        ]

        rstjinja(None, "source/user_guide/installation/index", source)

        assert ">=" in source[0]
        assert "&gt;" not in source[0]

    def test_dependency_tables_cover_every_extra(self, monkeypatch):
        requirements = run_docs_config(monkeypatch)["pybamm_requirements"]()

        metadata = importlib.metadata.metadata("pybamm")
        assert {extra["name"] for extra in requirements["extras"]} == set(
            metadata.get_all("Provides-Extra")
        )
        assert requirements["extras"][-1]["name"] == "all"
        assert "numpy" in {
            package["name"] for package in requirements["required_packages"]
        }

    @pytest.mark.parametrize("version", ["latest", "stable", "pybamm-v26.12.0.0"])
    def test_read_the_docs_builds_name_the_stable_page_as_canonical(
        self, monkeypatch, version
    ):
        built_url = f"https://docs.pybamm.org/en/{version}/"
        config = run_docs_config(
            monkeypatch, READTHEDOCS="True", READTHEDOCS_CANONICAL_URL=built_url
        )

        assert config["html_baseurl"] == "https://docs.pybamm.org/en/stable/"
        assert config["examples_gallery_hosted_url"] == built_url

    def test_local_builds_name_no_canonical_page(self, monkeypatch):
        monkeypatch.delenv("READTHEDOCS", raising=False)

        assert run_docs_config(monkeypatch)["html_baseurl"] == ""

    def test_llms_txt_is_copied_to_the_root_of_the_build(self, monkeypatch):
        extra_paths = run_docs_config(monkeypatch)["html_extra_path"]

        assert LLMS_TXT.is_file()
        assert LLMS_TXT.parent in {DOCS_DIRECTORY / path for path in extra_paths}

    def test_llms_txt_links_pages_and_gallery_sections_of_these_docs(self, monkeypatch):
        stable_docs_url = re.escape(run_docs_config(monkeypatch)["stable_docs_url"])
        links = re.findall(
            rf"\({stable_docs_url}([^)#]+)\.html(?:#([^)]+))?\)", LLMS_TXT.read_text()
        )
        gallery = tomllib.loads(
            (DOCS_DIRECTORY / "source" / "examples" / "gallery.toml").read_text()
        )
        sections = {section["id"] for section in gallery["section"]}

        assert links
        assert [
            page
            for page, _ in links
            if not any(
                (DOCS_DIRECTORY / f"{page}{suffix}").is_file()
                for suffix in (".rst", ".md", ".ipynb")
            )
        ] == []
        assert [
            anchor for _, anchor in links if anchor and anchor not in sections
        ] == []
