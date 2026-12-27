import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from app.rag_engine import FinBaseRAG
from app.ingest import run_ingestion

app = FastAPI(title="FinBase Customer Support Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db_path = os.path.join(os.path.dirname(__file__), "..", "vector_store")
if not os.path.exists(db_path) or not os.listdir(db_path):
    run_ingestion()

rag = FinBaseRAG()

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    conversation_id: str = "default_session"

@app.get("/")
def health_check():
    return {"status": "online", "service": "FinBase RAG Assistant"}

@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return rag.ask(req.question.strip(), req.conversation_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Assistant error: {str(e)}")

@app.post("/api/reset")
def reset_session(conversation_id: str = "default_session"):
    rag.sessions.pop(conversation_id, None)
    return {"status": "cleared", "conversation_id": conversation_id}