from pydantic import BaseModel, field_validator


class knowledgeIndexRequest(BaseModel):
    document_id: int
    title: str
    category: str = "通用"
    content: str


class knowledgeChunkItem(BaseModel):
    chunk_index: int
    content: str
    milvus_pk: str


class knowledgeIndexResponse(BaseModel):
    chunk_count: int = 0
    chunks: list[knowledgeChunkItem] = []


class FaqSyncRequest(BaseModel):
    id: int
    question: str
    answer: str
    category: str
    priority: str
    enabled: bool = True
    keywords: str = ''


class SimpleResponse(BaseModel):
    success: bool = True

class FaqDeleteRequest(BaseModel):
    ids:list[int] = []


class knowledgeDeleteRequest(BaseModel):
    ids:list[str] = []


class ChatRequest(BaseModel):
    session_id: str
    user_id: int
    question: str

    @field_validator("user_id", mode="before")
    @classmethod
    def parse_user_id(cls, value):
        if value is None or value == "":
            return 0
        if isinstance(value, str):
            return int(value)
        return value
