from typing import Any

from app.tool.base import register_tool, filter_by_question
from app.tool.init_data import POLICIES

# 默认学院
DEFAULT_COLLEGE = "计算机学院"


@register_tool("policy_query", "政策查询", "查询学院管理办法与规章制度：学籍管理、奖助学金、校园服务等")
async def policy_query(args: dict[str, Any]) -> dict[str, Any]:
    """查询学院政策。

    输入参数：question（用户原始问题，用于筛选条目）、college（学院，可选）。
    输出：{"college", "source", "items", "count"} 结构化政策数据。
    """
    college = str(args.get("college") or DEFAULT_COLLEGE)
    question = str(args.get("question") or "")
    items = filter_by_question(list(POLICIES), question)
    return {
        "college": college,
        "source": f"{college}规章制度",
        "items": items,
        "count": len(items),
    }
