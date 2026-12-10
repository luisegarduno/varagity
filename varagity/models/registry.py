"""Model client factory.

``reasoning`` and ``tool`` are aliases of ``default``: one llama.cpp server
hosts one model. Giving them servers of their own later needs no caller
edits.
"""

from typing import Literal, overload

from varagity.models.embeddings import EmbeddingsClient
from varagity.models.llm import LLMClient
from varagity.models.rerank import RerankClient

MODEL_TYPES: tuple[str, ...] = ("default", "embedding", "rerank", "reasoning", "tool")

# The LLM aliases, all served by the one llama.cpp server: the
# CHAT_MODEL_TYPE vocabulary, exposed by GET /api/config so the GUI's
# model-type controls offer exactly these.
LLM_MODEL_TYPES: tuple[str, ...] = ("default", "reasoning", "tool")

_LLM_TYPES: frozenset[str] = frozenset(LLM_MODEL_TYPES)


@overload
def get_model(model_type: Literal["embedding"]) -> EmbeddingsClient: ...


@overload
def get_model(model_type: Literal["rerank"]) -> RerankClient: ...


@overload
def get_model(model_type: Literal["default", "reasoning", "tool"]) -> LLMClient: ...


@overload
def get_model(model_type: str) -> EmbeddingsClient | LLMClient | RerankClient: ...


def get_model(model_type: str) -> EmbeddingsClient | LLMClient | RerankClient:
    """Build the client for a model type.

    Raises:
        ValueError: If ``model_type`` is not a known type (message lists the
            available ones).
    """
    if model_type == "embedding":
        return EmbeddingsClient()
    if model_type == "rerank":
        return RerankClient()
    if model_type in _LLM_TYPES:
        return LLMClient()
    raise ValueError(f"Unknown model_type {model_type!r}. Available: {list(MODEL_TYPES)}")
