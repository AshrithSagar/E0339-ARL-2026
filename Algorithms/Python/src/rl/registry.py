# src/rl/registry.py


class Registry[T]:
    """Name -> item lookup with clear errors. Reusable for algorithms, envs, loggers."""

    def __init__(self, kind: str) -> None:
        self._kind: str = kind
        self._items: dict[str, T] = {}

    def register(self, name: str, item: T) -> None:
        if name in self._items:
            raise KeyError(f"{self._kind} '{name}' is already registered")
        self._items[name] = item

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._items))
            raise KeyError(
                f"Unknown {self._kind} '{name}'. Available: {available}"
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._items)
