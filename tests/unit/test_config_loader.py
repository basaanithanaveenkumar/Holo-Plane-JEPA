from pathlib import Path
import pytest

from holo_plane_jepa.config.config_loader import ConfigLoader


def test_load_experiment_config_resolves_base_inheritance() -> None:
    """Loading the smoke-test config merges base.yaml and model configs."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg_path = repo_root / "configs" / "experiments" / "jepa_smoke_test.yaml"

    cfg = ConfigLoader().load(cfg_path)

    assert cfg["seed"] == 42
    assert cfg["model"]["type"] == "JepaModel"
    assert cfg["model"]["backbone"]["type"] == "VisionTransformer"
    assert cfg["model"]["backbone"]["img_size"] == 64
    assert cfg["model"]["backbone"]["patch_size"] == 8
    assert "_base_" not in cfg


def test_deep_merge_preserves_unmodified_sibling_keys(tmp_path: Path) -> None:
    """Child overrides update only targeted nested keys."""
    base_file = tmp_path / "base.yaml"
    child_file = tmp_path / "child.yaml"

    base_file.write_text(
        "model:\n  type: VisionTransformer\n  embed_dim: 192\n  depth: 6\n",
        encoding="utf-8",
    )
    child_file.write_text(
        "_base_: base.yaml\nmodel:\n  depth: 4\n",
        encoding="utf-8",
    )

    cfg = ConfigLoader().load(child_file)
    assert cfg["model"]["type"] == "VisionTransformer"
    assert cfg["model"]["embed_dim"] == 192
    assert cfg["model"]["depth"] == 4


def test_missing_config_raises_file_not_found(tmp_path: Path) -> None:
    """Loading a non-existent config path fails explicitly."""
    with pytest.raises(FileNotFoundError):
        ConfigLoader().load(tmp_path / "does_not_exist.yaml")


def test_circular_base_raises_value_error(tmp_path: Path) -> None:
    """Circular _base_ references are detected and rejected."""
    file_a = tmp_path / "a.yaml"
    file_b = tmp_path / "b.yaml"
    file_a.write_text("_base_: b.yaml\nx: 1\n", encoding="utf-8")
    file_b.write_text("_base_: a.yaml\ny: 2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Circular"):
        ConfigLoader().load(file_a)


def test_non_mapping_yaml_raises_value_error(tmp_path: Path) -> None:
    """Top-level non-dict YAML files are rejected."""
    bad_file = tmp_path / "list.yaml"
    bad_file.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mapping"):
        ConfigLoader().load(bad_file)
