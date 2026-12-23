import re
from typing import Any

from app.agent import get_services, AgentServices
from app.graph.state import AgentState, now_ms, append_trace

# LLM 改写结果里可能出现的列表符号
_LIST_PREFIX = re.compile(r"^\s*(?:[-*•]|\d+[.、)])\s*")


async def rewrite_queries(question: str, services: AgentServices) -> list[str]:
    prompt = (
        "你是查询改写器。请把用户问题拆分为可独立检索的子问题列表，最多3个，保持中文原意。\n"
        f"用户问题：{question}\n"
        "请输出最多3个子问题，每行一个，不要编号。"
    )
    try:
        answer = await services.llm.chat([{"role": "user", "content": prompt}])
    except Exception as e:
        return [question]

    queries = [_LIST_PREFIX.sub("", line).strip() for line in (answer or "").splitlines()]
    queries = [item for item in queries if item][:3]
    return queries


async def retrieve_node(state: AgentState) -> dict[str, Any]:
    start = now_ms()
    question = state.get("question", "")
    services = get_services()
    queries = await rewrite_queries(question, services)
    chunks = await services.retriever.recall(question, queries)
    summary = f"子问题={len(queries)} 召回切片= {len(chunks)}"
    append_trace(state, "retrieval", int(now_ms() - start), summary)
    return {
        "rewritten_queries": queries,
        "retrieved_chunks": chunks,
        "hit_type": "KNOWLEDGE" if state.get("hit_type") in (None, "", "NONE") else state.get("hit_type"),
    }
