import os
import glob
import json
from typing import List, TypedDict
from fastapi import FastAPI
from pydantic import BaseModel, ValidationError
import uvicorn
from langgraph.graph import StateGraph
from sentence_transformers import SentenceTransformer
import chromadb

# -----------------------------
# Embedding + ChromaDB setup
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client()
collection = client.get_or_create_collection("zepto_policies")

# Load and embed docs
import glob
for idx, filepath in enumerate(sorted(glob.glob("C:/CapstoneProject/support_assistant/docs/*.txt"))):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    embedding = model.encode(text).tolist()
    collection.add(documents=[text], embeddings=[embedding], ids=[f"doc_{idx+1}"])

# -----------------------------
# LangGraph State Definition
# -----------------------------
class State(TypedDict):
    query: str
    intent: str
    retrieved_chunks: List[str]
    answer: str
    sources: List[str]
    confidence: float

MOCK_LLM = os.getenv("MOCK_LLM", "1") == "1"

# -----------------------------
# Nodes
# -----------------------------
def classify_intent(state: State) -> State:
    q = state["query"].lower()
    keywords = ["delivery", "return", "refund", "membership", "tracking", "cancel", "gift card", "support hours"]
    if any(k in q for k in keywords):
        state["intent"] = "policy_question"
    else:
        state["intent"] = "general_question"
    return state

def retrieve_and_answer(state: State) -> State:
    results = collection.query(query_texts=[state["query"]], n_results=3)
    chunks = results["documents"][0]
    ids = results["ids"][0]
    state["retrieved_chunks"] = chunks
    state["sources"] = ids
    if MOCK_LLM:
        snippet = chunks[0][:200]
        state["answer"] = f"Based on the retrieved context: {snippet}"
        state["confidence"] = 1.0
    else:
        # Optional: call real LLM with structured prompt
        state["answer"] = f"LLM-generated answer based on {chunks[0]}"
        state["confidence"] = 0.9
    return state

def direct_answer(state: State) -> State:
    if MOCK_LLM:
        state["answer"] = "I can only answer questions about Zepto policies right now."
        state["sources"] = []
        state["confidence"] = 1.0
    else:
        state["answer"] = "LLM-generated general answer."
        state["sources"] = []
        state["confidence"] = 0.9
    return state

# -----------------------------
# Graph Wiring
# -----------------------------
graph = StateGraph(State)
graph.add_node("classify_intent", classify_intent)
graph.add_node("retrieve_and_answer", retrieve_and_answer)
graph.add_node("direct_answer", direct_answer)

graph.add_conditional_edges(
    "classify_intent",
    lambda s: s["intent"],
    {
        "policy_question": "retrieve_and_answer",
        "general_question": "direct_answer",
    },
)


graph.set_entry_point("classify_intent")

# -----------------------------
# FastAPI Setup
# -----------------------------
class AskRequest(BaseModel):
    query: str

class AskResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: float

app = FastAPI()

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    state = {"query": req.query, "intent": "", "retrieved_chunks": [], "answer": "", "sources": [], "confidence": 0.0}
    app_graph = graph.compile()
    final_state = app_graph.invoke(state)
    return AskResponse(answer=final_state["answer"], sources=final_state["sources"], confidence=final_state["confidence"])

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Server is running"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=7860, reload=True)
