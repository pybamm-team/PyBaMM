#
# Test dispatching mechanism in entry points
#
import importlib.metadata
from collections.abc import ItemsView, ValuesView

import pytest

import pybamm


class TestDispatch:
    def test_get_entries_sorted(self, monkeypatch):
        """Test that entry points are sorted by name, whatever order they are found in"""
        names = ["Zeta2030", "Alpha2020", "Mu2025"]
        entries = [
            importlib.metadata.EntryPoint(name, f"package:{name}", "test_group")
            for name in names
        ]
        monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: entries)
        found = pybamm.dispatch.entry_points.EntryPoint.get_entries("test_group")
        assert [entry.name for entry in found] == sorted(names)

    @pytest.mark.parametrize(
        "entry_points", [pybamm.parameter_sets, pybamm.dispatch.models]
    )
    def test_listed_in_sorted_order(self, entry_points):
        """Test that parameter sets and models are listed in sorted order"""
        assert list(entry_points) == sorted(entry_points)

    def test_model_loads_through_entry_points(self):
        """Test that a model loaded through Model() function is actually functional"""
        # Load model with build=False to avoid full initialization for faster testing
        model = pybamm.Model("SPM", build=False)

        assert hasattr(model, "name")
        assert hasattr(model, "variables")
        assert hasattr(model, "submodels")
        assert hasattr(model, "algebraic")
        assert hasattr(model, "rhs")

        assert "SPM" in str(model)

    @pytest.mark.parametrize(
        "name",
        [
            entry.name
            for entry in pybamm.dispatch.models.get_entries("pybamm_models")
            # Third-party plugins are not PyBaMM's to test
            if entry.value.startswith("pybamm.")
        ],
    )
    def test_every_model_entry_point_loads(self, name):
        """Test that every model entry point of PyBaMM resolves to a model class"""
        model_class = pybamm.dispatch.models._get_class(name)
        assert issubclass(model_class, pybamm.BaseModel)

    def test_getitem_returns_instance(self):
        """Test that __getitem__ returns an instantiated model"""
        model_instance = pybamm.dispatch.models["SPM"]
        assert hasattr(model_instance, "__class__")
        assert model_instance.__class__.__name__ == "SPM"

    def test_model_function(self):
        """Test Model function with arguments and options"""
        model = pybamm.Model("SPM")
        assert model.__class__.__name__ == "SPM"

        # Test Model function with options parameter
        options = {"thermal": "isothermal"}
        model = pybamm.Model("SPM", options)
        assert model.__class__.__name__ == "SPM"

    def test_items_and_values_return_mapping_views(self):
        """Test that items() and values() return Mapping view objects"""
        assert isinstance(pybamm.parameter_sets.items(), ItemsView)
        assert isinstance(pybamm.parameter_sets.values(), ValuesView)

    def test_views_with_unavailable_optional_dependency(self, monkeypatch):
        """Test view len, iteration, and membership with an unavailable entry"""
        calls = 0

        def unavailable():
            nonlocal calls
            calls += 1
            raise ModuleNotFoundError("missing optional dependency")

        monkeypatch.setattr(
            pybamm.parameter_sets,
            "_all_entries",
            {"Unloadable": unavailable, "Loadable": lambda: {"a": 1}},
        )

        items_view = pybamm.parameter_sets.items()
        values_view = pybamm.parameter_sets.values()

        assert len(items_view) == len(values_view) == len(pybamm.parameter_sets) == 2
        assert calls == 0

        assert list(items_view) == [("Loadable", {"a": 1})]
        assert list(values_view) == [{"a": 1}]

        assert ("Loadable", {"a": 1}) in items_view
        assert ("Unloadable", {"a": 1}) not in items_view
        assert ("Missing", {"a": 1}) not in items_view
        assert "not-a-pair" not in items_view

        assert {"a": 1} in values_view
        assert {"b": 2} not in values_view

    def test_get_docstring_handles_missing_doc(self, monkeypatch):
        """Test that get_docstring() returns an empty string when __doc__ is None"""

        def undocumented():
            return {}

        undocumented.__doc__ = None
        monkeypatch.setitem(
            pybamm.parameter_sets._all_entries, "Undocumented", undocumented
        )
        assert pybamm.parameter_sets.get_docstring("Undocumented") == ""
