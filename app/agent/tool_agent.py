import re
from typing import Any

from app.agent import emit_event
from app.graph.state import AgentState, now_ms, append_trace
from app.tool.base import detect_tool, registry
from app.tool.init_data import DEFAULT_TERM

_TERM_PATTERN = re.compile(r"\d{4}-\d{4}-\d")
_COLLEGE_PATTERN = re.compile(r"[一-龥]{2,8}学院")


def extract_term(question: str) -> str:
    """从问题中提取学期标识。

    输入：用户问题。
    输出：形如 2025-2026-2 的学期标识；未指定时返回默认学期。
    """
    match = _TERM_PATTERN.search(question or "")
    return match.group(0) if match else DEFAULT_TERM


def extract_college(question: str) -> str | None:
    """从问题中提取学院名称。

    输入：用户问题。
    输出：学院名称；未提及时返回 None。
    """
    match = _COLLEGE_PATTERN.search(question or "")
    return match.group(0) if match else None


def build_summary(tool_name: str, result: dict[str, Any]) -> str:
    """生成工具调用摘要（展示在工作台"工具调用次数"等看板中）。

    输入：工具名、工具结果。
    输出：摘要文本。
    """
    term = str(result.get("term", DEFAULT_TERM))
    if tool_name == "calendar_query":
        return term
    if tool_name == "course_query":
        return f"{term} 选课安排"
    if tool_name == "exam_query":
        return f"{term} 考试安排"
    college = str(result.get("college", "学院"))
    return f"{college} 政策"


async def tool_node(state: AgentState) -> dict[str, Any]:
    start = now_ms()
    question = state.get("question", "")
    tool_name, hits = detect_tool(question)
    if not tool_name:
        append_trace(state, "tool", int(now_ms() - start), "未识别到具体工具")
        return {"tool_calls": []}
    spec = registry.get(tool_name)
    if spec is None:
        append_trace(state, "tool", int(now_ms() - start), f"工具{tool_name} 未注册")
        return {"tool_calls": []}

    args: dict[str, Any] = {"question": question, "term": extract_term(question)}
    college = extract_college(question)
    if college:
        args["college"] = college
    success = True
    results: dict[str, Any] = {}
    summary = ""
    try:
        row = await spec.handler(args)
        result = row if isinstance(row, dict) else {"data": row}
        summary = build_summary(tool_name, result)
    except Exception as e:
        success = False
        summary = f"工具调用失败：{e}"

    tool_calls = {
        "name": tool_name,
        "lable": spec.label,
        "args": args,
        "success": success,
        "summary": summary,
        "result": result,
    }

    emit_event({
        "type": "tool",
        **tool_calls,
    })

    append_trace(state, "tool", int(now_ms() - start), f"工具={tool_name} 命中关键词={hits} 成功={success}")
    return {"tool_calls": [tool_calls]}
