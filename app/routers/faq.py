from typing import List, Any
from fastapi import APIRouter

from app.agent import get_services, AgentServices
from app.schemas.api_models import FaqSyncRequest, SimpleResponse, FaqDeleteRequest
from app.tool.init_data import FAQ_LIST


router = APIRouter()


#  初始化faq模块
async def faq_init():
    services = get_services()
    rows = await build_req_rows(services)
    services.store.upsert_faq(rows)


# 定义初始化处理问题数据的方法
async def build_req_rows(services: AgentServices) -> List[dict[str, Any]]:
    # 使用列表推倒式拿到问题数据
    text = [ f"{item['question']} {item['keywords']}" for item in FAQ_LIST ]
    # 调用agent获取到对应的数据
    vectors = await services.embedder.embed(text)
    # 使用列表推倒式设置对应的数据
    return [
        {
            "faq_id": f"faq_{item['id']}",
            "question": item["question"],
            "answer": item["answer"],
            "keywords": item["keywords"],
            "category": item["category"],
            "priority": item["priority"],
            "enabled": bool(item["enabled"]),
            "embedding": vector,
        }
        for item, vector in zip(FAQ_LIST, vectors, strict=True)
    ]

@router.post("/agent/faq/sync")
async def faq_sync(req: FaqSyncRequest) -> SimpleResponse:
    services = get_services()
    text = f"{req.question} {req.keywords}"
    vextor= (await services.embedder.embed(text))[0]
    services.store.upsert_faq([
        {
            "faq_id": f"faq_{req.id}",
            "question": req.question,
            "answer": req.answer,
            "keywords": req.keywords,
            "category": req.category,
            "priority": req.priority,
            "enabled": bool(req.enabled),
            "embedding": vextor,
        }
    ])
    return SimpleResponse(success=True)

@router.post("/agent/faq/delete")
async def faq_delete(req: FaqDeleteRequest) -> SimpleResponse:
    services = get_services()
    ids = [f"faq_{id}" for id in req.ids ]
    services.store.delete_faq(ids)
    return SimpleResponse(success=True)
