"""Component registry mapping string names to Python classes."""

from collections.abc import Callable
from typing import TypeVar

from loguru import logger

T = TypeVar("T", bound=type)


class Registry:
    """Stores named component classes for config-driven instantiation."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._modules: dict[str, type] = {}

    def register_module(
        self,
        name: str | None = None,
        force: bool = False,
    ) -> Callable[[T], T]:
        """Return a class decorator that registers a module under this registry."""

        def _decorator(cls: T) -> T:
            if not isinstance(cls, type):
                raise TypeError(f"Expected a class to register, got {type(cls)!r}")

            key = name if name is not None else cls.__name__
            if key in self._modules and not force:
                raise KeyError(
                    f"Module '{key}' is already registered in '{self.name}'."
                )

            self._modules[key] = cls
            logger.debug("Registered '{}' in '{}' registry.", key, self.name)
            return cls

        return _decorator

    def get(self, name: str) -> type:
        """Retrieve a registered class by name or raise KeyError."""
        if name not in self._modules:
            available = ", ".join(sorted(self._modules)) or "<empty>"
            raise KeyError(
                f"Module '{name}' not found in '{self.name}' registry. "
                f"Available: {available}"
            )
        return self._modules[name]

    def __contains__(self, name: str) -> bool:
        return name in self._modules

    def __repr__(self) -> str:
        return f"Registry(name={self.name!r}, modules={sorted(self._modules)})"
