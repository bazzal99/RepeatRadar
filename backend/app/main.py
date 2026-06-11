from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import documents, analysis

app = FastAPI(
    title="RepeatRadar API",
    description="PhD manuscript repetition detector & fixer",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(analysis.router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "RepeatRadar", "batch": 3}
