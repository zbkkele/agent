from typing import Any

from app.agent import get_services, emit_event
from app.agent.faq_agent import match_faq, LEVEL_EXACT, LEVEL_CANDIDATE
from app.graph.state import AgentState, now_ms, append_trace
from app.tool.base import detect_tool

HUMAN_KEYWORDS = ("转人工", "人工客服", "人工服务", "找老师", "问老师", "老师回复", "转接人工", "客服")

# 路由置信度基线（业务常量，非可配置阈值）
TOOL_BASE_CONFIDENCE = 0.7
TOOL_CONFIDENCE_STEP = 0.1
TOOL_MAX_CONFIDENCE = 0.95
RAG_BASE_CONFIDENCE = 0.5
HUMAN_CONFIDENCE = 0.0

# 各个意图对应前端思考中的文案
STATUS_TEXT = {
    "TOOL": "思考中：正在调用工具",
    "FAQ": "思考中：正在匹配 FAQ",
    "RAG": "思考中：正在检索知识库",
    "HUMAN": "思考中：正在识别意图",
}


def is_human_request(question: str) -> bool:
    text = question.strip()
    return any(keyword in text for keyword in HUMAN_KEYWORDS)


async def _lll_route(question: str) -> str | None:
    services = get_services()
    prompt = (
        f"你是意图分类器。请判断用户问题属于以下哪一类：FAQ、RAG、TOOL、HUMAN。只输出意图名称。\n"
        f"可用工具：校历查询、选课查询、考试查询、政策查询。\n"
        f"用户问题：{question}\n"
        "请只输出：FAQ、RAG、TOOL 或 HUMAN 之一。"
    )
    try:
        answer = await services.llm.chat([{"role": "user", "content": prompt}])
    except Exception as e:
        return None
    upper = (answer or "").upper()
    for intent in ("TOOL", "FAQ", "HUMAN", "RAG"):
        if intent in upper:
            return intent
    return None


async def router_node(state: AgentState) -> dict[str, Any]:
    start = now_ms()
    question = state.get("question", "")
    services = get_services()
    intent = "RAG"
    hit_type = "KNOWLEDGE"
    confidence = 0.5
    faq_mach: dict[str, Any] | None = None
    if is_human_request(question):
        intent, hit_type, confidence = "HUMAN", "HUMAN", 0.0
    else:
        faq_mach = await match_faq(question, services)
        if faq_mach.get("level") == LEVEL_EXACT:
            intent, hit_type = "FAQ", "FAQ_EXACT"
            confidence = float(faq_mach.get("score", 0.0))
        else:
            tool_name, hits = detect_tool(question)
            if tool_name and hits > 0:
                intent, hit_type = "TOOL", "TOOL"
                confidence = min(TOOL_MAX_CONFIDENCE, TOOL_BASE_CONFIDENCE + TOOL_CONFIDENCE_STEP * hits)
            elif faq_mach.get("level") == LEVEL_CANDIDATE:
                intent, hit_type = "FAQ", "FAQ_CANDIDATE"
                confidence = float(faq_mach.get("score", 0.0))
            else:
                llm_intent = await _lll_route(question)
                if llm_intent == "HUMAN":
                    intent, hit_type, confidence = "HUMAN", "HUMAN", HUMAN_CONFIDENCE
                elif llm_intent == "FAQ":
                    intent, hit_type = "FAQ", "FAQ_CANDIDATE"
                    confidence = float(faq_mach.get("score", 0.0))
                elif llm_intent == "TOOL":
                    intent, hit_type = "TOOL", "TOOL"
                    confidence = TOOL_BASE_CONFIDENCE

    emit_event({
        "type": "meta",
        "sessionId": state.get("session_id", ""),
        "intent": intent,
        "hitType": hit_type,
        "status": STATUS_TEXT.get(intent, STATUS_TEXT['RAG']),
        "conversationTitle": question[:20]
    })

    summary = f"意图={intent} 命中方式={hit_type} 置信度={confidence:.2f}"
    append_trace(state, "router", int(now_ms() - start), summary)
    return {
        "intent": intent,
        "hit_type": hit_type,
        "confidence": confidence,
        "faq_mach": faq_mach,
    }
