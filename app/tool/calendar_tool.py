from typing import Any

from app.tool.base import filter_by_question, register_tool
from app.tool.init_data import load_calendar


@register_tool("calendar_query", "校历查询", description="查询校历安排，学期起止，法定假期，期末考试周，补考安排")
async def calendar_query(args: dict[str, Any]) -> dict[str, Any]:
    calendar = load_calendar()
    term = args.get("term") or calendar.get("term")
    question = args.get("question")
    items = filter_by_question(calendar.get("events", []), question)
    return {
        "term": term,
        "termName": calendar.get("termName", term),
        "items": items,
        "count": len(items),
        "source": calendar.get("source", ""),
    }
