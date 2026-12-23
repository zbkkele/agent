import os
from typing import Any

from app.agent import get_services
from app.graph.state import AgentState, now_ms, append_trace
from app.retrieval.retriever import merge_by_parent


async def rerank_node(state: AgentState) -> dict[str, Any]:
    start = now_ms()
    question = state.get('question', "")
    chunks = state.get("retrieved_chunks", [])
    services = get_services()

    if not chunks:
        append_trace(state, "rerank", int(now_ms() - start), "无候选切片，跳过重排")
        return {"reranked_chunks": [], "confidence": 0.0}

    documents = [str(chunk.get("content", "")) for chunk in chunks]

    scores: list[dict[str, Any]] = []
    try:
        scores = await services.rerank.rerank(question, documents, int(os.getenv("RERANK_KEEP")))

    except Exception as e:
        print(e)

    reranked: list[dict[str, Any]] = []

    if scores:
        for score_item in scores:
            index = score_item.get("index", -1)
            if 0 <= index < len(chunks):
                chunk = dict(chunks[index])
                chunk["score"] = float(score_item.get("score", 0.0))
                reranked.append(chunk)
    else:
        reranked = [dict(chunk) for chunk in chunks]

    filtered = [chunk for chunk in reranked if float(chunk.get("score", 0.0)) >= float(os.getenv("RERANK_SCORE"))]
    merged = merge_by_parent(filtered, int(os.getenv("PARENT_TOP_K")))
    kept = merged[:int(os.getenv("RERANK_KEEP"))]

    confidence = max(float(chunk.get("score", 0.0)) for chunk in kept)
    summary = f"候选={len(chunks)} 阈值过滤={len(filtered)} 父段落合并={len(merged)} 保留={len(kept)} 最高分={confidence:.3f}"
    append_trace(state, "rerank", int(now_ms() - start), summary)
    return {"reranked_chunks": kept, "confidence": confidence}
