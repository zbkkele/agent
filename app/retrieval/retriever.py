import os
from typing import Any

from app.retrieval.bm25 import BM25Index
from app.retrieval.embedding import Embedder
from app.retrieval.milvus_store import MilvusVectorStore


class Retriever:

    def __init__(self, store: MilvusVectorStore, embedder: Embedder):
        self._store = store
        self._embedder = embedder
        self._bm25_cache: tuple[int, BM25Index] | None = None

    def _bm25_index(self, rows: list[dict[str, Any]], revision: int) -> BM25Index:
        if self._bm25_cache is None or self._bm25_cache[0] != revision:
            corpus = {
                str(row.get("chunk_id", "")): str(row.get("content", ""))
                for index, row in enumerate(rows)
            }
            self._bm25_cache = (revision, BM25Index(corpus))
        return self._bm25_cache[1]

    async def recall(self, question: str, sub_queries: list[str]) -> list[dict[str, Any]]:
        queries = [question, *sub_queries]
        revision = self._store.revision
        rows = self._store.load_chunks()
        ranked_lists: list[list[str]] = []

        vectors = await self._embedder.embed(queries)
        for index, vector in enumerate(vectors):
            limit = int(os.getenv("CHILD_TOP_K", "20")) if index == 0 else int(os.getenv("SUB_QUERY_TOP_K", "8"))
            try:
                hits = self._store.search_chunk(vector, limit)
            except Exception as e:
                hits = []
            ranked_lists.append([hit.get("chunk_id", "") for hit in hits])

        bm25 = self._bm25_index(rows, revision)
        for query in queries:
            ranked_lists.append([doc_id for doc_id, _ in bm25.search(query, int(os.getenv("CHILD_TOP_K", "20")))])

        fused: dict[str, float] = {}
        for ranked in ranked_lists:
            for rank, chunk_id in enumerate(ranked):
                if chunk_id:
                    fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (60 + rank + 1)

        if not fused:
            return []

        row_map = {str(row.get("chunk_id", "")): row for row in rows}

        candidates: list[dict[str, Any]] = []
        for chunk_id, score in sorted(fused.items(), key=lambda x: x[1], reverse=True):
            row = row_map[chunk_id]
            if row is None:
                continue
            candidates.append(
                {
                    "chunkId": chunk_id,
                    "milvusPK": chunk_id,
                    "documentId": str(row.get("document_id", "")),
                    "chunkIndex": int(row.get("chunk_index", 0)),
                    "title": row.get("title", ""),
                    "category": row.get("category", ""),
                    "content": row.get("content", ""),
                    "score": round(score, 6),
                    "parentContent": row.get("parent_content", ""),
                }
            )
        return candidates


def split_parent_child(content: str) -> list[dict[str, Any]]:
    text = content.strip()
    if text == "":
        return []
    chunks: list[dict[str, Any]] = []
    for parent in _split_parents(text):
        for child in _split_children(parent):
            chunks.append({
                "chunkIndex": len(chunks),
                "content": child,
                "parentContent": parent,
            })
    return chunks


def _split_parents(content: str) -> list[str]:
    parent_size = int(os.getenv("CHUNK_PARENT_SIZE", "800"))
    parents: list[str] = []
    buffer = ""
    for paragraph in (part.strip() for part in content.split("\n\n") if part.strip()):
        if buffer and len(buffer) + len(paragraph) + 2 > parent_size:
            parents.append(buffer)
            buffer = ""
        buffer = f"{buffer}\n\n{paragraph}" if buffer else paragraph
    if buffer:
        parents.append(buffer)

    result: list[str] = []
    for parent in parents:
        while len(parent) > parent_size:
            result.append(parent[:parent_size])
            parent = parent[parent_size:]
        if parent.strip():
            result.append(parent)
    return result


def _split_children(parent: str) -> list[str]:
    child_size = int(os.getenv("CHUNK_CHILD_SIZE", "300"))
    overlap = int(os.getenv("CHUNK_OVERLAP", "50"))
    step = max(child_size - overlap, 0)
    children: list[str] = []
    start = 0
    while start < len(parent):
        piece = parent[start:start + child_size]
        if piece.strip():
            children.append(piece)
        if start + child_size > len(parent):
            break
        start += step
    return children


def merge_by_parent(
    chunks: list[dict[str, Any]],
    parent_top_k: int,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen_parents:set[tuple[str,str]] = set()
    for chunk in chunks:
        parent = str(chunk.get("parentContent", ""))
        if not parent:
            merged.append(chunk)
            continue
        key = (str(chunk.get("documentId","")),parent)
        if key in seen_parents or ( parent_top_k <= len(seen_parents)):
            continue
        seen_parents.add(key)
        merged.append(chunk)
    return merged

