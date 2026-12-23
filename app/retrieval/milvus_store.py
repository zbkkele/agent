"""封装向量数据库"""
import dataclasses
import os
from typing import Any

from pymilvus import MilvusClient, DataType
from pymilvus.milvus_client import IndexParams


@dataclasses.dataclass
class CollectionSpec:
    """单个集合的配置信息（集合名、主键、字段类型等）"""
    name: str                           # 集合在 Milvus 里的名字
    pk_field: str                       # 主键字段名（唯一标识一条数据）
    text_fields: tuple[str, ...]        # 文本类型字段名列表（建表时都是 VARCHAR）
    bool_fields: tuple[str, ...]        # 布尔类型字段名列表（建表时是 BOOL）
    description: str                    # 集合的中文说明，仅用于阅读

    @property
    def output_fields(self) -> list[str]:
        """查询时需要返回的字段：主键 + 所有文本字段 + 所有布尔字段

        注意：不包含 embedding 向量字段，因为检索时不需要把向量本身取回来。
        """
        return [self.pk_field, *self.text_fields, *self.bool_fields]


SPEC_CHUNK = CollectionSpec(
    name=os.getenv("MILVUS_COLLECTION_CHUNK"),
    pk_field="chunk_id",
    text_fields=("document_id", "title", "category", "chunk_index", "content", "parent_content",),
    bool_fields=("visible",),
    description="知识切片向量集合"
)

SPEC_FAQ = CollectionSpec(
    name=os.getenv("MILVUS_COLLECTION_FAQ"),
    pk_field="faq_id",
    text_fields=("question", "answer", "keywords", "category", "priority",),
    bool_fields=("enabled",),
    description="常见问题向量集合"
)


class MilvusVectorStore:
    """Milvus 向量存储客户端

    负责：连接 Milvus、确保集合存在并加载、对两个集合做增删改查。
    两个集合共用同一个 MilvusClient 连接。
    """

    def __init__(self, ) -> None:
        self._chunk = SPEC_CHUNK
        self._faq = SPEC_FAQ
        self._revision = 0
        self._client: Any = None
        self._loaded: set[str] = set()

    @property
    def revision(self):
        return self._revision

    def _connect(self, spec: CollectionSpec):
        """创建 Milvus 客户端连接（懒加载，只在第一次需要时调用）

        从环境变量读取主机和端口，拼接成 http URI。
        注意：参数 spec 当前没有实际使用，保留是为了和其他方法签名统一。
        """
        host = os.getenv("MILVUS_HOST", "localhost")
        port = os.getenv("MILVUS_PORT", "19530")
        self._client = MilvusClient(uri=f"http://{host}:{port}")

    def _ready(self, spec: CollectionSpec):
        """确保集合可用：已连接 → 集合存在 → 已加载到内存

        流程：
        1. 如果该集合已经加载过，直接返回（避免重复操作）；
        2. 如果客户端还没创建，先连接；
        3. 如果集合不存在，先按配置创建；
        4. 加载集合（load 后才能被检索），并记录到 _loaded。
        """
        if spec.name in self._loaded:
            return
        if self._client is None:
            self._connect(spec)
        if not self._client.has_collection(collection_name=spec.name):
            self._create(spec)
        self._client.load_collection(collection_name=spec.name, )
        self._loaded.add(spec.name)

    def _create(self, spec: CollectionSpec):
        """根据配置在 Milvus 中创建集合（表结构 + 向量索引）"""
        schema = self._client.create_schema()
        # 主键字段：字符串类型，最长 64，设为主键
        schema.add_field(field_name=spec.pk_field, datatype=DataType.VARCHAR, is_primary=True, max_length=64)
        # 向量字段：浮点向量，维度从环境变量读取（默认 1024）
        schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR,
                         dim=os.getenv("EMBEDDING_DIMENSION", "1024"))
        # 文本字段：全部建成 VARCHAR，最长 65535
        for field in spec.text_fields:
            schema.add_field(field_name=field, datatype=DataType.VARCHAR, max_length=65535)
        # 布尔字段：建成 BOOL
        for field in spec.bool_fields:
            schema.add_field(field_name=field, datatype=DataType.BOOL)
        # 为 embedding 向量字段建索引（检索时靠它做相似度搜索）
        index_params = IndexParams()
        index_params.add_index(field_name="embedding")
        self._client.create_collection(collection_name=spec.name, schema=schema, index_params=index_params)

    #  封装知识库操作
    def upsert_chunk(self, row: list[dict[str, Any]]) -> None:
        """批量写入或更新知识切片（存在则更新，不存在则插入）"""
        self._upsert(self._chunk, row)

    def delete_chunk(self, ids: list[str]) -> None:
        """按主键 ID 批量删除知识切片"""
        self._delete(self._chunk, ids)

    def search_chunk(self, vector: list[float], limit: int) -> list[dict[str, Any]]:
        """用向量相似度检索知识切片，返回最相近的 limit 条"""
        return self._search(self._chunk, vector, limit)

    def load_chunks(self) -> list[dict[str, Any]]:
        """全量取出知识切片集合里的所有数据"""
        return self._all_rows(self._chunk)

    #  封装知识库操作
    def upsert_faq(self, row: list[dict[str, Any]]) -> None:
        self._upsert(self._faq, row)

    def delete_faq(self, ids: list[str]) -> None:
        self._delete(self._faq, ids)

    def search_faq(self, vector: list[float], limit: int) -> list[dict[str, Any]]:
        return self._search(self._faq, vector, limit)

    def load_faqs(self) -> list[dict[str, Any]]:
        return self._all_rows(self._faq)

    # 封装增删查改
    def _upsert(self, spec: CollectionSpec, rows: list[dict[str, Any]]) -> None:
        """写入、更新"""
        if not rows:
            return
        self._ready(spec)
        self._client.upsert(collection_name=spec.name, data=rows)
        self._revision += 1


    def _delete(self, spec: CollectionSpec, value: list[str]) -> None:
        self._ready(spec)
        self._client.delete(collection_name=spec.name, ids=value)
        self._revision += 1

    def _search(self, spec: CollectionSpec, vector: list[float], limit: int) -> list[dict[str, Any]]:
        self._ready(spec)

        results = self._client.search(
            collection_name=spec.name,
            data=[vector],
            anns_field="embedding",
            limit=limit,
            output_fields=spec.output_fields,
        )
        result: list[dict[str, Any]] = []
        for hits in results:
            for hit in hits:
                row = dict(hit.get("entity") or {})
                pk = hit.get(spec.pk_field)
                row[spec.pk_field] = pk
                row["id"] = pk
                row["score"] = float(hit.get("distance", 0.0))
                result.append(row)
        return result

    def _all_rows(self, spec: CollectionSpec) -> list[dict[str, Any]]:
        self._ready(spec)
        its = self._client.query_iterator(collection_name=spec.name,
                                          batch_size=1000,
                                          filter="",
                                          output_fields=spec.output_fields, )
        rows: list[dict[str, Any]] = []
        while True:
            batch = its.next()
            if not batch:
                break
            rows.extend(batch)
        return [{**row, spec.pk_field: row.get(spec.pk_field)} for row in rows]


def create_vector_store() -> MilvusVectorStore:
    return MilvusVectorStore()
