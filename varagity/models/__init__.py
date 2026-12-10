"""Self-hosted model clients.

llama.cpp and infinity both speak the OpenAI ``/v1`` surface, so the
``openai`` SDK pointed at local base URLs is the client for chat and
embeddings; infinity's ``/rerank`` and llama.cpp's ``/tokenize`` aren't SDK
methods and go through ``httpx``. Obtain clients via
``varagity.models.registry.get_model``.
"""

from varagity.models.embeddings import EmbeddingsClient
from varagity.models.llm import LLMClient, clean_response
from varagity.models.registry import get_model
from varagity.models.rerank import RerankClient, RerankResult

__all__ = [
    "EmbeddingsClient",
    "LLMClient",
    "RerankClient",
    "RerankResult",
    "clean_response",
    "get_model",
]
