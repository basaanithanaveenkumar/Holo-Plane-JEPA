import pytest

from holo_plane_jepa.registries.builder import build_from_cfg
from holo_plane_jepa.registries.registry import Registry


def test_registry_register_and_build() -> None:
    """Registered classes can be looked up and instantiated via build_from_cfg."""
    dummy_reg = Registry("dummy")

    @dummy_reg.register_module()
    class DummyBlock:
        def __init__(self, width: int, scale: float = 1.0) -> None:
            self.width = width
            self.scale = scale

    instance = build_from_cfg({"type": "DummyBlock", "width": 32, "scale": 0.5}, dummy_reg)
    assert isinstance(instance, DummyBlock)
    assert instance.width == 32
    assert instance.scale == 0.5


def test_registry_rejects_duplicate_registration() -> None:
    """Registering two classes with the same name fails unless force=True."""
    dummy_reg = Registry("dummy")

    @dummy_reg.register_module()
    class SameName:
        pass

    with pytest.raises(KeyError, match="already registered"):
        @dummy_reg.register_module()
        class SameName:  # noqa: F811
            pass


def test_build_from_cfg_errors_on_missing_type_or_unknown_name() -> None:
    """Missing 'type' or unregistered class names raise KeyError."""
    dummy_reg = Registry("dummy")

    with pytest.raises(KeyError, match="type"):
        build_from_cfg({"width": 16}, dummy_reg)

    with pytest.raises(KeyError, match="not found"):
        build_from_cfg({"type": "MissingClass"}, dummy_reg)
