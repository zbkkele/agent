from typing import Any

from langgraph.constants import START, END
from langgraph.graph import StateGraph

from app.agent.generate_node import generate_node
from app.agent.human_handoff_agent import handoff_node
from app.agent.retrieval_agent import retrieve_node
from app.agent.tool_agent import tool_node
from app.graph.state import AgentState
from app.schemas.api_models import ChatRequest
from app.agent.router_agent import router_node
from app.agent.rerank_agent import rerank_node
from app.agent.faq_agent import faq_node


def route_after_router(state: AgentState) -> str:
    """路由节点之后的条件边。

    输入：AgentState（intent）。
    输出：下一个节点名 faq / retrieval / tool / handoff。
    """
    intent = state.get("intent", "RAG")
    if intent == "FAQ":
        return "faq"
    if intent == "TOOL":
        return "tool"
    if intent == "HUMAN":
        return "handoff"
    return "retrieval"



def route_after_faq(state: AgentState) -> str:
    """FAQ 节点之后的条件边。

    输入：AgentState（hit_type）。
    输出：命中 -> generate；未命中 -> retrieval（转 RAG 链路）。
    """
    hit_type = state.get("hit_type", "NONE")
    return "generate" if hit_type in ("FAQ_EXACT", "FAQ_CANDIDATE") else "retrieval"


def route_after_rerank(state: AgentState) -> str:
    """重排节点之后的条件边。

    输入：AgentState（reranked_chunks）。
    输出：有切片 -> generate；无切片 -> handoff（低置信兜底）。
    """
    return "generate" if state.get("reranked_chunks") else "handoff"



def build_graph() -> Any:
    """
        构造并编译状态图
        输入：AgentState
        输出：generate|handoff
    """
    graph = StateGraph(AgentState)
    graph.add_node("router",router_node)
    graph.add_node("faq",faq_node)
    graph.add_node("retrieval",retrieve_node)
    graph.add_node("rerank",rerank_node)
    graph.add_node("tool",tool_node)
    graph.add_node("handoff",handoff_node)
    graph.add_node("generate",generate_node)

    graph.add_edge(START,"router")
    graph.add_conditional_edges("router",route_after_router,{
        "faq":"faq", "retrieval": "retrieval", "tool": "tool", "handoff": "handoff"
    })
    graph.add_conditional_edges(
        "faq",
        route_after_faq,
        {"generate": "generate", "retrieval": "retrieval"},
    )
    graph.add_edge("retrieval", "rerank")
    graph.add_conditional_edges(
        "rerank",
        route_after_rerank,
        {"generate": "generate", "handoff": "handoff"},
    )
    graph.add_edge("tool", "generate")
    graph.add_edge("handoff", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


_graph:Any = None

def get_graph() -> Any:
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph

def build_initial_state(req: ChatRequest) -> AgentState:
    """根据请求构造初始状态。

    输入：ChatRequest、生效配置。
    输出：AgentState 初始字典。
    """
    return {
        "session_id": req.session_id,
        "user_id": req.user_id,
        "question": req.question,
        "intent": "",
        "rewritten_queries": [],
        "faq_match": None,
        "retrieved_chunks": [],
        "tool_calls": [],
        "answer": "",
        "references": [],
        "confidence": 0.0,
        "need_human": False,
        "trace": [],
        "hit_type": "NONE",
        "handover": None
    }
