from collections.abc import AsyncIterator
from typing import List, Any

from langchain_openai import ChatOpenAI
from openai import base_url

from app.models import ModuleServiceError

LLM_TIMEOUT = 60
LLM_RETRIES = 2

class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.3,
                 top_p: float = 0.9, max_tokens: int = 2048) -> None:
        try:
            self._client = ChatOpenAI(
                model=model,
                temperature=temperature,
                top_p=top_p,
                base_url=base_url,
                api_key=api_key,
                max_retries=LLM_RETRIES,
                timeout=LLM_TIMEOUT,
                extra_body={"max_tokens": max_tokens}
            )
        except Exception as e:
            raise ModuleServiceError(f"LLM 客户端初始化失败 {e}") from e


    async def chat(self, message: List[dict[str, Any]]) -> str:
        try:
            response = await self._client.ainvoke(message)
        except Exception as e:
            raise ModuleServiceError(f"LLM 调用失败{e}") from e

        return _text(response.content)

    async def chat_stream(self, message: list[dict[str, Any]]) -> AsyncIterator[str]:
        try:
            async for chunk in self._client.astream(message):
                text = _text(chunk.content)
                if text:
                    yield text
        except Exception as e:
            raise ModuleServiceError(f"LLM 流式调用失败{e}") from e

def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, List):
        return "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))

    return ""