import pytest
from src import stc_bridge

requires_companion = pytest.mark.skipif(
    not stc_bridge.has_companion_code(), reason="companion forecasting code not installed")


@requires_companion
def test_stc_root_exists():
    root = stc_bridge.stc_root()
    assert root.is_dir(), f"Companion code not found at {root}"
    assert (root / "utils" / "data_loader.py").is_file()


@pytest.mark.skipif(not stc_bridge.stc_root().is_dir(), reason="STC_ROOT does not point to a data root")
def test_datasets_registry_has_our_four():
    ds = stc_bridge.datasets_registry()
    for name in ("sdwpf", "metr-la", "pems-bay", "solar-al"):
        assert name in ds


def test_datasets_registry_falls_back_to_data_layout(tmp_path, monkeypatch):
    """A root with data but no companion code still resolves the four benchmark files."""
    monkeypatch.setenv("STC_ROOT", str(tmp_path))
    ds = stc_bridge.datasets_registry()
    assert ds == stc_bridge.DATA_LAYOUT
    assert ds is not stc_bridge.DATA_LAYOUT


@requires_companion
def test_data_layout_matches_companion_registry():
    ds = stc_bridge.datasets_registry()
    for name, entry in stc_bridge.DATA_LAYOUT.items():
        assert {k: ds[name][k] for k in entry} == entry


def test_datasets_registry_bad_root_raises_filenotfound(tmp_path, monkeypatch):
    monkeypatch.setenv("STC_ROOT", str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError, match="STC_ROOT"):
        stc_bridge.datasets_registry()


def test_model_loaders_does_not_cache_broken_module(tmp_path, monkeypatch):
    """A failed exec_module() must not leave a partially-initialised module behind in
    sys.modules, or the next call would skip re-execution and return a misleading
    AttributeError instead of the real error."""
    import sys
    monkeypatch.delitem(sys.modules, "stc_evaluate_all", raising=False)
    monkeypatch.setattr(stc_bridge, "stc_root", lambda: tmp_path)
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "evaluate_all.py").write_text("raise RuntimeError('boom')\n")

    try:
        with pytest.raises(RuntimeError, match="boom"):
            stc_bridge.model_loaders()
        assert "stc_evaluate_all" not in sys.modules
    finally:
        monkeypatch.delitem(sys.modules, "stc_evaluate_all", raising=False)


@requires_companion
def test_model_loaders_survive_a_local_scripts_package(tmp_path, monkeypatch):
    """This repository has its own `scripts` package; the bridge must not resolve through it."""
    import sys
    shadow = tmp_path / "scripts"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "scripts", raising=False)
    import scripts
    assert scripts.__file__ == str(shadow / "__init__.py"), "shadow package not in effect"

    loaders = stc_bridge.model_loaders()
    assert len(loaders) == 3
    assert all(callable(f) for f in loaders)
