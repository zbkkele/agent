from asyncio import timeout
from typing import List, Any

import httpx
from langchain_core.embeddings import Embeddings


class EmbeddingClient(Embeddings):
    """Embedding 客户端：调用 OpenAI 兼容的 /embeddings 接口，把文本转成向量。

    继承 LangChain 的 Embeddings 基类，需实现 embed_documents（批量）
    和 embed_query（单条）两个方法。
    """
    def __init__(self, base_url: str, api_key: str, model: str, dimension: int):
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._dimension = dimension

    # 定义模型方法
    def embed_documents(self, text: List[str]) -> List[List[float]]:
        """批量把多条文本转换为向量（入库时使用）。

        参数：
        - text：待向量化的文本列表
        返回：
        - 与输入顺序一致的向量列表，每个向量是一个 float 列表
        """
        if not text:
            return []

        payload: dict[str, Any] = { "model": self._model, "input": text }
        headers = { "Content-Type": "application/json" }
        headers = { "Authorization": f"Bearer {self._api_key}" }
        url = f"{self._base_url}/embeddings"
        try:
            with httpx.Client(timeout=30) as client:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                # 获取请求的数据
                data: dict[str, Any] = response.json()
        except httpx.HTTPError as e:
            raise ModuleNotFoundError(f"Embedding 调用失败{e}") from e
        except ValueError as e:
            raise ModuleNotFoundError(f"Embedding 响应解析失败{e}") from e

        items = sorted(data.get("data", []), key=lambda item:item.get("index", 0))
        vectors = [ item.get("embedding") for item in items ]
        if len(vectors) != len(text):
            return ModuleNotFoundError(f"Embedding 返回的数据不匹配 期望{len(text)}，实际{len(vectors)}")
        for vector in vectors:
            if len(vector) != self._dimension:
                raise ModuleNotFoundError("Embedding 向量数据不匹配")
        return vectors

    def embed_query(self, text: str) -> List[float]:
        """把单条查询文本转换为向量（检索时使用）。

        内部复用批量方法，只取第一条结果。
        注意：原代码调用的是 embed_document（单数），与上面的
        embed_documents（复数）名称不一致，保留原样。
        """
        return self.embed_document([text])[0]
