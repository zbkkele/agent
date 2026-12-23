from typing import Any

import httpx
from httpx import HTTPError

from app.models import ModuleServiceError


class RerankClient:
    def __init__(self, base_url: str, api_key: str, model: str):
        self._base_url = base_url
        self._api_key = api_key
        self._model = model

    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[dict[str, Any]]:
        if not documents:
            return []
        payload = {"model": self._model, "query": query, "documents": documents, "top_n": top_n}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"}
        url = f"{self._base_url}/rerank"
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                data: dict[str, Any] = response.json()
        except HTTPError as e:
            raise ModuleServiceError(f"Rerank 调用失败: {e}") from e
        except ValueError as e:
            raise ModuleServiceError(f"Rerank 解析失败: {e}") from e

        results = data.get("results", [])
        scored = [{"index": int(item.get("index", 0)), "score": float(item.get("relevance_score", 0.0))} for item in
                  results]
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_n]
