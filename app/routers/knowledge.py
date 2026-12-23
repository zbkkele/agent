from typing import List, Any

from fastapi import APIRouter

from app.agent import get_services
from app.retrieval.retriever import split_parent_child
from app.schemas.api_models import knowledgeIndexRequest, knowledgeIndexResponse, knowledgeChunkItem, \
    knowledgeDeleteRequest, SimpleResponse

router = APIRouter()

@router.post("/agent/knowledge/index")
async def index_knowledge(req: knowledgeIndexRequest) -> knowledgeIndexResponse:
    return await _index_document(req)

async def _index_document(req: knowledgeIndexRequest) -> knowledgeIndexResponse:
    # 获取全局服务集合（里面包含 embedder 向量化客户端、store 向量库客户端等）
    services = get_services()
    # 把文档正文按“父子切片”策略切分成多个 chunk（子切片 + 父级上下文）
    chunks = split_parent_child(req.content)
    # 对所有子切片的文本批量向量化；没有切片时返回空列表
    # 注意：这里调用的是 services.embedder.embed（与前面 EmbeddingClient 的方法名可能不同，保留原样）
    vectors = await services.embedder.embed([chunk.get("content", "") for chunk in chunks]) if chunks else []
    # rows：要写入 Milvus 的完整数据（含向量和所有标量字段）
    rows: List[dict[str, Any]] = []
    # items：返回给调用方的简要切片信息（不含向量，避免响应过大）
    items: list[dict[str, Any]] = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        chunk_id = f"doc_{req.document_id}_{chunk['chunkIndex']}"
        rows.append({
            "chunk_id": chunk_id,
            "document_id": str(req.document_id),
            "title": req.title,
            "category": req.category,
            "chunk_index": str(chunk["chunkIndex"]),
            "content": chunk["content"],
            "parent_content": chunk["parentContent"],
            "visible": True,
            "embedding": vector                         # 向量索引
        })
        items.append({
            "chunk_index": chunk["chunkIndex"],
            "content": chunk["content"],
            "milvus_pk": chunk_id
        })
    # 将整个数据写入向量数据库
    services.store.upsert_chunk(rows)
    # 返回给调用方的响应结果，包含切片总数和切片列表
    return knowledgeIndexResponse(chunk_count=len(items), chunks=items)


@router.post("/agent/knowledge/delete")
async def delete_knowledege(req: knowledgeDeleteRequest) -> SimpleResponse:
    services = get_services()
    services.store.delete_chunk(req.ids)
    return SimpleResponse(success=True)
