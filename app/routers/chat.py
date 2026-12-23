import json
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from collections.abc import AsyncIterator

from app.graph.graph import build_initial_state, get_graph
from app.graph.state import now_ms
from app.schemas.api_models import ChatRequest
from app.agent import AgentServices, get_services

router = APIRouter()


# --------------------------------------------------------------------- 工具函数
def sse_event(event_type: str, payload: dict[str, Any]) -> str:
    """组装一个 SSE 事件块。

    输入：事件类型（meta/delta/reference/tool/done/error）、事件数据。
    输出：``event: <type>\\ndata: <单行 JSON>\\n\\n`` 形式的字符串。
    """
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_type}\ndata: {data}\n\n"


def build_done_payload(state: dict[str, Any], session_id: str, duration_ms: int) -> dict[str, Any]:
    """组装 SSE ``done`` 事件数据（契约 5.2）。

    输入：最终状态、会话 ID、耗时。
    输出：done 事件字典。
    """
    need_human = bool(state.get("need_human", False))
    return {
        "sessionId": session_id,
        "messageId": None,  # 消息主键由 Java 侧落库后回填
        "answer": state.get("answer", "") or "",
        "intent": state.get("intent", "NONE") or "NONE",
        "hitType": state.get("hit_type", "NONE") or "NONE",
        "confidence": float(state.get("confidence", 0.0) or 0.0),
        "needHuman": need_human,
        "references": state.get("references", []) or [],
        "toolCalls": state.get("tool_calls", []) or [],
        "handover": state.get("handover") if need_human else None,
        "durationMs": duration_ms,
        "trace": state.get("trace", []) or [],
    }



# @router.post("/agent/chat/stream")
# async def chat_stream(req: ChatRequest) -> StreamingResponse:
#     start = now_ms()
#     initial_state = build_initial_state(req)
#     session_id = req.session_id
#     graph = get_graph()
#
#     async def event_stream() -> AsyncIterator[str]:
#         final_state: dict[str, Any] = {}
#         try:
#             async for mode, chunk in graph.astream(initial_state, stream_mode=["custom", "values"]):
#                 if mode == "custom":
#                     payload = dict(chunk)
#                     event_type = str(payload.pop("type", ""))
#                     if event_type:
#                         yield sse_event(event_type, payload)
#                 else:
#                     final_state = dict(chunk)
#
#             duration_ms = int(now_ms() - start)
#             yield sse_event("done",build_done_payload(final_state,session_id,duration_ms))
#         except Exception as e:
#             yield sse_event("error", {
#                 "code":"AI_SERVER_ERROR",
#                 "message":str(e),
#                 "retryable":True
#             })
#
#     return StreamingResponse(event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"})


@router.post("/agent/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    services: AgentServices = get_services()

    start = now_ms()
    initial_state = build_initial_state(req)
    session_id = req.session_id
    graph = get_graph()

    async def event_stream() -> AsyncIterator[str]:
        final_state: dict[str, Any] = {}
        try:
            async for mode, chunk in graph.astream(
                initial_state,
                stream_mode=["custom", "values"]
            ):
                if mode == "custom":
                    payload = dict(chunk)
                    event_type = str(payload.pop("type", ""))
                    if event_type:
                        yield sse_event(event_type, payload)
                else:
                    final_state = chunk

            yield sse_event("done", build_done_payload(
                state=final_state,
                session_id=session_id,
                duration_ms=now_ms() - start,
            ))
        except Exception as e:
            yield sse_event("error", {
                "code": "AI_SERVER_ERROR",
                "message": str(e),
                "retryable": True,
            })

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
