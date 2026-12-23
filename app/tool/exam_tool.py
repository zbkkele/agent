from typing import Any

from app.tool.base import register_tool, filter_by_question
from app.tool.init_data import EXAM_SCHEDULE, DEFAULT_TERM


@register_tool("exam_query", "考试查询", "查询考试安排：期末考试周、补考安排、英语四六级")
async def exam_query(args: dict[str, Any]) -> dict[str, Any]:
    """查询考试安排。

    输入参数：question（用户原始问题，用于筛选条目）、term（学期，可选）。
    输出：{"term", "source", "items", "count"} 结构化考试数据。
    """
    term = str(args.get("term") or DEFAULT_TERM)
    question = str(args.get("question") or "")
    items = filter_by_question(list(EXAM_SCHEDULE), question)
    return {
        "term": term,
        "source": "教务处考试安排",
        "items": items,
        "count": len(items),
    }
