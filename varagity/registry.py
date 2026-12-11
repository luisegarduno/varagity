"""The registry behind every pluggable family.

Parsers, chunking strategies, retrieval methods, chat engines, graph engines
and message sources each keep one ``Registry`` in their package's ``base.py``.
An implementation registers itself with ``@register("name")`` when its module
is imported, and the package ``__init__`` imports every implementation module,
so adding one is a new file plus its import line, with no caller edits. The
retrievers, chat engines and graph engines also have their names in a
``varagity.config`` validator's tuple, which a new one joins (that module's
docstring says why).
"""

from collections.abc import Callable
from typing import Any


class Registry[T](dict[str, T]):
    """One pluggable family: each registered name maps to the one instance of its class.

    A ``dict``, so callers iterate it and tests patch entries in and out of it
    directly.
    """

    def __init__(self, kind: str) -> None:
        """Create an empty registry.

        Args:
            kind: The family's noun, as a lookup error names it
                (``"retrieval method"``).
        """
        super().__init__()
        self.kind = kind

    def register[C: type[Any]](self, name: str) -> Callable[[C], C]:
        """Class decorator: instantiate the class and file the instance under ``name``."""

        def deco(cls: C) -> C:
            self[name] = cls()
            return cls

        return deco

    def lookup(self, name: str) -> T:
        """Return the instance registered under ``name``.

        Raises:
            KeyError: Nothing is registered under ``name``; the message lists
                what is.
        """
        if name not in self:
            raise KeyError(f"Unknown {self.kind} {name!r}. Available: {list(self)}")
        return self[name]
