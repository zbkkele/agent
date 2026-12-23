from dataclasses import dataclass, field
from typing import Any, Callable

from app.retrieval.bm25 import tokenize

TOOL_ROUTE_RULES: list[tuple[str, str, list[str]]] = [
    ("calendar_query", "校历查询", ["校历", "开学", "放假", "假期", "上课时间", "学期开始", "学期结束", "校历安排"]),
    ("course_query", "选课查询", ["选课", "重修", "退课", "补选", "课表", "学分"]),
    ("exam_query", "考试查询", ["考试", "期末", "四六级", "四级", "六级", "补考", "考试周", "重修成绩"]),
    ("policy_query", "政策查询",
     ["政策", "规定", "管理办法", "转专业", "休学", "复学", "奖学金", "助学金", "宿舍", "报修", "学院规定"]),
]


@dataclass
class ToolSpec:
    name: str
    label: str
    description: str
    handler: Callable[[dict[str, Any]], Any]


@dataclass
class ToolResult:
    name: str
    label: str
    args: dict[str, Any] = field(default_factory=dict)
    success: bool = True
    summary: str = ""
    result: dict[str, Any] = field(default_factory=dict)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, name: str, label: str, description: str) -> Callable:
        def decorator(handler: Callable[[dict[str, Any]], Any]) -> Callable:
            self._tools[name] = ToolSpec(name, label, description, handler)
            return handler

        return decorator

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def __contains__(self, name: str) -> bool:
        return name in self._tools


registry = ToolRegistry()


def register_tool(name: str, label: str, description: str) -> Callable:
    return registry.register(name, label, description)


def detect_tool(question: str) -> tuple[str | None, int]:
    text = (question or "").strip()
    best_name: str | None = None
    best_hits = 0
    for name, _label, keywords in TOOL_ROUTE_RULES:
        hits = sum(1 for keyword in keywords if keyword in text)
        if hits > best_hits:
            best_name, best_hits = name, hits
    return best_name, best_hits



def filter_by_question(items: list[dict[str, Any]], question: str) -> list[dict[str, Any]]:
    """按问题中的关键词过滤数据列表。

    输入：数据列表列表、用户问题。
    输出：命中的数据列表（按命中度降序）；若无命中则返回全部。
    """
    if not items:
        return []
    question_tokens = set(tokenize(question))
    if not question_tokens:
        return items
    scored: list[tuple[int, dict[str, Any]]] = []
    for item in items:
        text = " ".join(str(value) for value in item.values())
        overlap = len(question_tokens & set(tokenize(text)))
        scored.append((overlap, item))
    matched = [item for overlap, item in scored if overlap > 0]
    if not matched:
        return items
    matched.sort(key=lambda item: -len(set(tokenize(" ".join(str(v) for v in item.values()))) & question_tokens))
    return matched

