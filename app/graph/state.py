"""
    langGraph状态定义
    agentStart是整条智能体是整条链路共享的状态载体
    由langgraph的StartGraph在节点之间传递
"""
import time
from typing import TypedDict, List, Any

"""
/**
 * 智能体链路状态。
 *
 * 字段说明：
 * - session_id / user_id / question：请求入参；
 * - intent：路由结果（FAQ / RAG / TOOL / HUMAN，契约第 7 节）；
 * - rewritten_queries：查询改写得到的子问题列表；
 * - faq_match：命中的 FAQ（问题 / 答案 / 相似度 / 命中级别）；
 * - retrieved_chunks：向量 + BM25 融合召回后的切片；
 * - reranked_chunks：重排并按阈值过滤后的切片；
 * - tool_calls：工具调用记录（名称 / 参数 / 结果 / 是否成功）；
 * - answer：最终答案全文；
 * - references：引用来源列表；
 * - confidence：置信度 0~1；
 * - need_human：是否需要转人工；
 * - trace：链路追踪（节点 / 耗时 / 摘要）；
 * - hit_type：命中方式（FAQ_EXACT / FAQ_CANDIDATE / KNOWLEDGE / TOOL / HUMAN / NONE）；
 * - handover：转人工工单信息（仅 need_human=True 时有值）。
 */
"""

class AgentState(TypedDict, total=False):
    session_id: str
    user_id: str | None
    question: str | None
    intent: str
    rewritten_queries: List[str]
    faq_match: dict[str, Any] | None
    retrieved_chunks: List[dict[str, Any]]
    reranked_chunks: List[dict[str, Any]]
    tool_calls: List[dict[str, Any]]

    answer: str
    references: List[dict[str, Any]]
    confidence: float
    need_human: bool
    trace: List[dict[str, Any]]
    hit_type: str
    handover: dict[str, Any] | None

def append_trace(state: AgentState, node: str, cost_ms: int, summary: str) -> None:
    """
    向状态中追加一条链路追踪记录（原地修改 state["trace"]）。

    输入：state、节点名、节点耗时（毫秒）、节点摘要。
    输出：无返回值，直接修改传入的 state。
    """
    trace = state.setdefault("trace", [])
    trace.append({
        "node": node,
        "costMs": cost_ms,
        "summary": summary
    })

def now_ms() -> float:
    return time.perf_counter()
