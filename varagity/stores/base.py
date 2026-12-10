"""Shared store lifecycle plumbing.

Every persistent store in this package owns a single client or connection and
exposes an idempotent ``ClosingContextMixin.close``.
``ClosingContextMixin`` supplies the identical ``with``-statement wiring
they all need — enter returns the store, exit closes it — so each store only
writes the ``close`` body that actually differs (a pgvector connection, an
Elasticsearch client).
"""

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self


class ClosingContextMixin(ABC):
    """Context-manager plumbing over a store's own ``close``.

    Mixed into the pgvector, Elasticsearch, settings, and conversation
    stores: entering the ``with`` block yields the store, leaving it calls
    ``close``. ``__exit__`` returns ``None``, so an exception raised
    inside the block propagates unchanged.
    """

    @abstractmethod
    def close(self) -> None:
        """Release the underlying client or connection (idempotent)."""

    def __enter__(self) -> Self:
        """Enter a context that closes the store on exit."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the store on context exit."""
        self.close()
