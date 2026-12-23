from collections import OrderedDict
from typing import List

from app.models.embedding_client import EmbeddingClient


class Embedder:
    def __init__(self, client: EmbeddingClient):
        self._client = client
        self._cache: OrderedDict[str, List[float]] = OrderedDict()
        self._cache_size = 2048

    async def embed(self, texts: List[str]) -> List[List[float]]:
        pending = [ text for text in dict.fromkeys(texts) if text not in self._cache]
        if pending:
            vectors = await self._client.aembed_documents(pending)
            for text, vector in zip(pending, vectors, strict=True):
                self._put_cache(text, vector)
        return [ self._cache[text] for text in texts]


    def _put_cache(self, text: str, vector: list[float]) -> None:
        self._cache[text] = vector
        self._cache.move_to_end(text)
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
