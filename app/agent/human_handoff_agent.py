import os
from typing import Any

from app.agent.router_agent import is_human_request
from app.graph.state import AgentState, now_ms, append_trace

QUESTION_TYPE_RULES: list[tuple[str, list[str]]] = [
    ("设施报修", ["报修", "维修", "漏水", "断电", "空调", "宿舍", "热水"]),
    ("学籍管理", ["休学", "复学", "转专业", "退学", "学籍", "转班", "保留学籍"]),
    ("教务咨询", ["选课", "考试", "成绩", "挂科", "重修", "毕业", "论文", "答辩", "四六级"]),
]

URGENCY_KEYWORDS = ["紧急", "很急", "急", "投诉", "无法上课", "漏水", "断电", "马上"]

RISK_KEYWORDS = ["投诉", "举报", "处分", "奖学金", "争议", "纠纷", "不公平", "举报信"]


def detect_question_type(question: str) -> str:
    text = question.strip()
    for question_type, keywords in QUESTION_TYPE_RULES:
        if any(keyword in text for keyword in keywords):
            return question_type
    return "人工服务"


def build_summary(question: str, intent: str) -> str:
    text = question.strip().replace("\n", " ")
    if (len(text) > 30):
        text = text[:30]
    return f"{intent} {text}"


def detect_urgency(question: str) -> str:
    text = question.strip()
    return "HIGH" if any(keyword in text for keyword in URGENCY_KEYWORDS) else "MEDIUM"


def detect_risk_type(question: str) -> str:
    text = question.strip()
    return "HIGH" if any(keyword in text for keyword in RISK_KEYWORDS) else "LOW"


async def handoff_node(state: AgentState) -> dict[str, Any]:
    start = now_ms()
    question = state.get('question', "")
    intent = state.get('intent', "HUMAN")
    confidence = state.get('confidence', 0.0)

    explicit = is_human_request(question)

    if not explicit or confidence < float(os.environ.get('HUMAN_THRESHOLD', 0.35)):
        append_trace(state, "handoff", int(now_ms() - start), f"无需转人工,置信度={confidence:.3f}")
        return {"need_human": False, "handover": None}

    reason = "用户要求转人工" if explicit else f"置信度{confidence:.3f} 低于阈值{os.environ.get('HUMAN_THRESHOLD', 0.35)}"
    handover = {
        "questionType": detect_question_type(question),
        "urgency": detect_urgency(question),
        "riskLevel": detect_risk_type(question),
        "summary": build_summary(question, intent),
    }
    append_trace(state, "handoff", int(now_ms() - start), f"转人工：{reason}")
    return {
        "need_human": True,
        "handover": handover,
    }
