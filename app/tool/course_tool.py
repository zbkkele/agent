from typing import Any

from app.tool.base import register_tool, filter_by_question
from app.tool.init_data import COURSE_SCHEDULE, DEFAULT_TERM


@register_tool("course_query", "选课查询", "查询选课时间安排：第一轮/第二轮选课、补选退课、重修选课")
async def course_query(args: dict[str, Any]) -> dict[str, Any]:
    """查询选课安排。

    输入参数：question（用户原始问题，用于筛选条目）、term（学期，可选）。
    输出：{"term", "source", "items", "count"} 结构化选课数据。
    """
    term = str(args.get("term") or DEFAULT_TERM)
    question = str(args.get("question") or "")
    items = filter_by_question(list(COURSE_SCHEDULE), question)
    return {
        "term": term,
        "source": "教务系统选课安排",
        "items": items,
        "count": len(items),
    }
