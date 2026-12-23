import json
from typing import Any

from app.agent import get_services, emit_event
from app.agent.faq_agent import LEVEL_EXACT, LEVEL_CANDIDATE
from app.graph.state import AgentState, now_ms, append_trace

# 置信度常量（业务常量 ）
CONFIDENCE_FAQ_CANDIDATE_FACTOR = 0.8
CONFIDENCE_TOOL_SUCCESS = 0.92
CONFIDENCE_TOOL_EMPTY = 0.6
CONFIDENCE_RAG_FLOOR = 0.4

# 引用摘要最大长度
REFERENCE_SNIPPET_LENGTH = 200


def select_mode(state: AgentState) -> tuple[str, dict[str, Any]]:
    """选择生成模式并组装结构化上下文。

    输入：AgentState。
    输出：(模式, 上下文字典)。模式取值 FAQ / TOOL / RAG / HUMAN / GENERAL 。
    """
    if state.get("need_human"):
        return "HUMAN", {"handover": state.get("handover") or {}}

    faq_match = state.get("faq_match") or {}
    if faq_match.get("level") == LEVEL_EXACT:
        return "FAQ", {"faq": faq_match}

    tool_calls = state.get("tool_calls") or []
    successful_tool = next((item for item in tool_calls if item.get("success")), None)
    if successful_tool:
        return "TOOL", {"tool": successful_tool}

    if faq_match.get("level") == LEVEL_CANDIDATE:
        return "FAQ", {"faq": faq_match}

    chunks = state.get("reranked_chunks") or []
    if chunks:
        return "RAG", {"chunks": chunks}

    return "GENERAL", {}


def resolve_context_text(chunk: dict[str, Any]) -> str:
    """取该切片用于喂给模型的正文。

    优先用父段落：子块是检索命中的最小单位（语义集中、找得准），
    但硬切后可能停在句子中间，丢掉限定条件与时间状语；
    父段落按自然段切分、语义完整，能把被切掉的部分补回来。
    没有父段落时（历史数据）回落到子块。

    输入：单个切片。
    输出：喂给模型的正文。
    """
    return str(chunk.get("parentContent") or chunk.get("content", ""))


def build_context_text(mode: str, context: dict[str, Any], chunks: list[dict[str, Any]]) -> str:
    """把结构化上下文转成提示词文本（供真实 LLM 使用）。

    输入：生成模式、上下文、切片列表。
    输出：可读的资料文本。
    """
    if mode == "FAQ":
        faq = context.get("faq") or {}
        return f"[常见问题] {faq.get('question', '')}\n{faq.get('answer', '')}"
    if mode == "TOOL":
        tool = context.get("tool") or {}
        return f"[工具数据] {tool.get('label', '')}\n{json.dumps(tool.get('result', {}), ensure_ascii=False)}"
    if mode == "HUMAN":
        handover = context.get("handover") or {}
        return f"[转人工] {handover.get('summary', '')}"
    if mode == "RAG":
        lines = []
        for index, chunk in enumerate(chunks, start=1):
            lines.append(
                f"[知识片段{index}] {chunk.get('title', '')}（{chunk.get('category', '')}）\n{resolve_context_text(chunk)}")
        return "\n".join(lines)
    return ""


def build_messages(question: str, context_text: str) -> list[dict[str, Any]]:
    """构造 LLM 消息列表。

    输入：用户问题、对话历史、资料文本。
    输出：OpenAI 兼容的 messages 列表。
    """
    system = "你是 SmartCampus 校园智能助理，为高校师生提供教务、政策、通知公告类问答服务。回答需准确、简洁、可核实。\n\n你是 SmartCampus 校园智能助理。请基于提供的参考资料回答用户问题。\n\n要求：1) 优先使用参考资料中的事实；2) 信息不足时明确说明并建议转人工；3) 回答简洁分条，使用 Markdown；4) 不要编造政策与时间。"

    parts: list[str] = [f"【用户问题】\n{question}"]
    if context_text:
        parts.append(f"【参考资料】\n{context_text}")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


def build_references(mode: str, context: dict[str, Any], chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """组装引用来源。

    输入：生成模式、上下文、切片列表。
    输出：引用来源列表。
    """
    references: list[dict[str, Any]] = []
    if mode == "FAQ":
        faq = context.get("faq") or {}
        references.append(
            {
                "title": faq.get("question", ""),
                "source": faq.get("category", "常见问题库"),
                "snippet": str(faq.get("answer", ""))[:REFERENCE_SNIPPET_LENGTH],
                "score": float(faq.get("score", 0.0)),
                "url": None,
            }
        )
    elif mode == "TOOL":
        tool = context.get("tool") or {}
        result = tool.get("result") or {}
        items = result.get("items") or []
        snippet = "；".join(
            f"{item.get('name', '')}({item.get('start', '')}~{item.get('end', '')})" for item in items[:3]
        )
        references.append(
            {
                "title": f"{tool.get('label', '教务数据')}查询结果",
                "source": result.get("source", "教务系统"),
                "snippet": snippet or tool.get("summary", ""),
                "score": CONFIDENCE_TOOL_SUCCESS,
                "url": None,
            }
        )
    elif mode == "RAG":
        for chunk in chunks:
            references.append(
                {
                    "title": chunk.get("title", ""),
                    "source": chunk.get("category", "知识库"),
                    "snippet": resolve_context_text(chunk)[:REFERENCE_SNIPPET_LENGTH],
                    "score": float(chunk.get("score", 0.0)),
                    "url": None,
                }
            )
    return references


def compute_confidence(mode: str, context: dict[str, Any], chunks: list[dict[str, Any]],
                       state_confidence: float) -> float:
    """计算最终置信度。

    输入：生成模式、上下文、切片列表、节点流转过程中的置信度。
    输出：0~1 的置信度。
    """
    if mode == "HUMAN":
        return 0.0
    if mode == "FAQ":
        faq = context.get("faq") or {}
        score = float(faq.get("score", 0.0))
        if faq.get("level") == LEVEL_EXACT:
            return score
        return round(score * CONFIDENCE_FAQ_CANDIDATE_FACTOR, 4)
    if mode == "TOOL":
        tool = context.get("tool") or {}
        items = (tool.get("result") or {}).get("items") or []
        return CONFIDENCE_TOOL_SUCCESS if items else CONFIDENCE_TOOL_EMPTY
    if mode == "RAG":
        scores = [float(chunk.get("score", 0.0)) for chunk in chunks]
        return max(max(scores, default=0.0), CONFIDENCE_RAG_FLOOR)
    return state_confidence


async def generate_node(state: AgentState) -> dict[str, Any]:
    start = now_ms()
    question = state.get("question", "")
    chunks = state.get("reranked_chunks", [])
    services = get_services()
    mode, context = select_mode(state)
    context_text = build_context_text(mode, context, chunks)
    messages = build_messages(question, context_text)
    pieces: list[str] = []
    try:
        async for piece in services.llm.chat_stream(messages):
            pieces.append(piece)
            emit_event({
                "type": "delta",
                "text": piece,
            })
    except Exception as e:
        pieces.append("抱歉，AI服务暂时不可用，请稍后重试或转人工处理")

    answer = "".join(pieces)
    references = build_references(mode, context, chunks)
    confidence = compute_confidence(mode, context, chunks, float(state.get("confidence", 0.0)))
    for reference in references:
        emit_event({"type": "reference", **reference})

    summary = f"模式={mode} 答案长度{len(answer)} 置信度={confidence:.3f}"
    append_trace(state, "generate", int(now_ms() - start), summary)
    return {
        "answer": answer,
        "references": references,
        "confidence": confidence,
    }
