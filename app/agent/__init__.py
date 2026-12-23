# 初始化
import os
from dataclasses import dataclass
from typing import Any

from langgraph.config import get_stream_writer
from openai import api_key

from app.models.embedding_client import EmbeddingClient
from app.models.llm_client import LLMClient
from app.models.rerank_client import RerankClient
from app.retrieval.embedding import Embedder
from app.retrieval.milvus_store import MilvusVectorStore, create_vector_store
from app.retrieval.retriever import Retriever


@dataclass
class AgentServices:
    """
        全局运行期服务器
        输出：各智能体通过 getService 获取容器
    """

    store:MilvusVectorStore  ## Milvus 向量存储
    embedder: Embedder      ## 向量索引  将数据添加向量索引
    llm: LLMClient
    retriever: Retriever
    rerank: RerankClient

def build_services() -> AgentServices:
    store = create_vector_store()
    embedder = Embedder(
        client=EmbeddingClient(
            base_url=os.getenv("EMBEDDING_BASE_URL"),
            api_key=os.getenv("EMBEDDING_API_KEY"),
            model=os.getenv("EMBEDDING_MODEL"),
            dimension=int(os.getenv("EMBEDDING_DIMENSION"))
        ),
    )
    llm = LLMClient(
        base_url=os.getenv("LLM_BASE_URL"),
        api_key=os.getenv("LLM_API_KEY"),
        model=os.getenv("LLM_MODEL"),
        temperature=os.getenv("LLM_TEMPERATURE"),
        top_p=float(os.getenv("LLM_TOP_P")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS")),
    )
    rerank = RerankClient(
        base_url=os.getenv("RERANK_BASE_URL"),
        api_key=os.getenv("RERANK_API_KEY"),
        model=os.getenv("RERANK_MODEL"),
    )
    retriever = Retriever(store, embedder)
    return AgentServices(store, embedder, llm, retriever, rerank)

_services: AgentServices | None = None

def get_services() -> AgentServices:
    global _services
    if _services is None:
        _services = build_services()
    return _services


def emit_event(event: dict[str, Any]) -> None:
    try:
        wirte = get_stream_writer()
        if wirte is not None:
            wirte.write(event)
    except Exception as e:
        pass
