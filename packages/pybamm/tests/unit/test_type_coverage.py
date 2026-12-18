import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[4] / "scripts" / "type_coverage.py"
spec = importlib.util.spec_from_file_location("type_coverage", SCRIPT)
type_coverage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(type_coverage)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(type_coverage, "ROOT", tmp_path)
    monkeypatch.setattr(type_coverage, "FLOORS", tmp_path / "type-coverage.json")
    return tmp_path


def write_report(directory, *modules):
    path = directory / "report.json"
    path.write_text(
        json.dumps(
            {
                "module_reports": [
                    {
                        "name": name.removesuffix(".__init__"),
                        "path": f"{name.replace('.', '/')}.py",
                        "n_typed": typed,
                        "n_typable": typable,
                    }
                    for name, typed, typable in modules
                ]
            }
        )
    )
    return path


def write_floors(directory, floors):
    (directory / "type-coverage.json").write_text(json.dumps(floors))


class TestTypeCoverage:
    @pytest.mark.parametrize(
        ("module", "packages", "expected"),
        [
            ("pybamm.meshes.meshes", ["pybamm", "pybamm.meshes"], "pybamm.meshes"),
            ("pybamm.meshes", ["pybamm", "pybamm.meshes"], "pybamm.meshes"),
            ("pybamm.meshesx", ["pybamm.meshes"], None),
            ("pybamm.util", ["pybamm.solvers"], None),
            ("pybamm.util", ["pybamm", "pybamm.solvers"], "pybamm"),
            # The root floor covers its own modules, not a new subpackage's
            ("pybamm.newpkg.module", ["pybamm", "pybamm.solvers"], None),
        ],
    )
    def test_package_of_picks_the_longest_match(self, module, packages, expected):
        assert type_coverage.package_of(module, packages) == expected

    @pytest.mark.parametrize(
        ("module", "expected"),
        [
            ("pybamm.meshes.meshes", "pybamm.meshes"),
            ("pybamm.util", "pybamm"),
            ("pybamm", "pybamm"),
        ],
    )
    def test_default_package_of_a_new_floor(self, module, expected):
        assert type_coverage.default_package(module) == expected

    def test_coverage_by_package_sums_each_package_and_the_total(self):
        report = {
            "module_reports": [
                {"name": "pybamm.meshes.meshes", "n_typed": 4, "n_typable": 10},
                {"name": "pybamm.meshes.uniform_mesh", "n_typed": 5, "n_typable": 10},
                {"name": "pybamm.util", "n_typed": 1, "n_typable": 4},
                {"name": "pybamm.empty", "n_typed": 0, "n_typable": 0},
            ]
        }

        counts = type_coverage.coverage_by_package(report, ["pybamm.meshes"])

        assert counts == {
            "pybamm.meshes": (9, 20),
            "pybamm": (1, 4),
            type_coverage.TOTAL: (10, 24),
        }

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(13.397, 13.3), (13.3, 13.3), (30.0, 30.0)],
    )
    def test_floor_of_rounds_down_to_one_decimal(self, value, expected):
        assert type_coverage.floor_of(value) == expected

    def test_passes_when_coverage_meets_the_floor(self, isolated, capsys):
        write_floors(isolated, {"pybamm.meshes": 50.0, "total": 50.0})
        report = write_report(
            isolated,
            ("pybamm.meshes.meshes", 5, 10),
            ("pybamm.meshes.uniform_mesh", 5, 10),
        )

        assert type_coverage.main(["--report", str(report)]) == 0
        out = capsys.readouterr().out
        assert "BELOW FLOOR" not in out
        assert "can rise" not in out

    def test_fails_when_coverage_falls_below_the_floor(self, isolated, capsys):
        write_floors(isolated, {"pybamm.meshes": 60.0, "total": 60.0})
        report = write_report(isolated, ("pybamm.meshes.meshes", 5, 10))

        assert type_coverage.main(["--report", str(report)]) == 1
        out = capsys.readouterr().out
        assert "BELOW FLOOR" in out
        assert "Coverage fell below the floor for: pybamm.meshes, total" in out

    def test_fails_when_a_package_has_no_floor(self, isolated, capsys):
        report = write_report(isolated, ("pybamm.meshes.meshes", 5, 10))

        assert type_coverage.main(["--report", str(report)]) == 1
        out = capsys.readouterr().out
        assert "No floor recorded for: pybamm.meshes, total" in out

    def test_suggests_recording_a_floor_that_can_rise(self, isolated, capsys):
        write_floors(isolated, {"pybamm.meshes": 40.0, "total": 40.0})
        report = write_report(isolated, ("pybamm.meshes.meshes", 5, 10))

        assert type_coverage.main(["--report", str(report)]) == 0
        out = capsys.readouterr().out
        assert "can rise" in out
        assert "Coverage rose; record it" in out

    def test_update_raises_and_adds_floors(self, isolated, capsys):
        write_floors(isolated, {"pybamm.meshes": 40.0, "total": 50.0})
        report = write_report(
            isolated,
            ("pybamm.meshes.meshes", 5, 10),
            ("pybamm.meshes.uniform_mesh", 7, 10),
            # No floor for pybamm.solvers, so it is added under its own subpackage.
            ("pybamm.solvers.solution", 1, 4),
        )

        assert type_coverage.main(["--update", "--report", str(report)]) == 0
        assert (
            "Updated type-coverage.json: 2 raised, 1 added" in capsys.readouterr().out
        )
        written = json.loads(type_coverage.FLOORS.read_text())
        assert written == {
            "pybamm.meshes": 60.0,
            "pybamm.solvers": 25.0,
            "total": 54.1,
        }
        assert list(written) == ["pybamm.meshes", "pybamm.solvers", "total"]

    def test_new_subpackage_beside_a_root_floor_gets_its_own(self, isolated, capsys):
        write_floors(isolated, {"pybamm": 50.0, "total": 50.0})
        report = write_report(
            isolated, ("pybamm.util", 5, 10), ("pybamm.newpkg.module", 1, 4)
        )

        assert type_coverage.main(["--report", str(report)]) == 1
        assert "No floor recorded for: pybamm.newpkg" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("siblings", "expected"),
        [([], 0.0), ([("pybamm.newpkg.module", 5, 5)], 50.0)],
    )
    def test_new_package_counts_initializer_before_update(
        self, isolated, siblings, expected
    ):
        write_floors(isolated, {"pybamm": 100.0})
        report = write_report(
            isolated,
            ("pybamm.__init__", 5, 5),
            ("pybamm.newpkg.__init__", 0, 5),
            *siblings,
        )
        args = ["--report", str(report)]

        assert type_coverage.main([*args, "--update"]) == 0
        floors = json.loads(type_coverage.FLOORS.read_text())
        assert floors["pybamm.newpkg"] == pytest.approx(expected)
        assert type_coverage.main(args) == 0

    def test_update_never_lowers_a_floor(self, isolated, capsys):
        write_floors(isolated, {"pybamm.meshes": 80.0, "total": 80.0})
        report = write_report(isolated, ("pybamm.meshes.meshes", 5, 10))

        assert type_coverage.main(["--update", "--report", str(report)]) == 1
        assert "BELOW FLOOR" in capsys.readouterr().out
        assert json.loads(type_coverage.FLOORS.read_text()) == {
            "pybamm.meshes": 80.0,
            "total": 80.0,
        }
