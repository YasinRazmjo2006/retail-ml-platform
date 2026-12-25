"""Smoke test: dashboard module imports cleanly."""

import importlib


def test_dashboard_module_imports():
    mod = importlib.import_module("retail_intel.dashboard.app")
    assert callable(getattr(mod, "main", None))


def test_dashboard_data_loaders_handle_missing(monkeypatch):
    from retail_intel.dashboard import app as dash_app

    # Cache should not fail even if path missing
    dash_app.load_manifest.clear()
    result = dash_app.load_manifest("does_not_exist_xyz")
    assert result == {}
