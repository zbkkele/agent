from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from app.routers.faq import faq_init
from app.routers.knowledge import router as knowledge_router
from app.routers.chat import router as chat_router
from app.routers.faq import router as faq_router
from dotenv import load_dotenv

# 引入项目资源文件
load_dotenv()

# 初始化问题数据
@asynccontextmanager
async def lifespan(app: FastAPI):
    await faq_init()
    yield

app = FastAPI(lifespan=lifespan)
app.include_router(knowledge_router)
app.include_router(faq_router)
app.include_router(chat_router)

@app.get("/")
def helloWorld():
    return "Hello World"



if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
