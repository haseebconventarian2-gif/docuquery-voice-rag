import os
import pickle
import numpy as np
import faiss
import requests

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

INDEX_PATH = "faiss_index/docs.index"
CHUNKS_PATH = "faiss_index/chunks.pkl"

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@app.get("/", include_in_schema=False)
def chat_page():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")



faiss_index = faiss.read_index(INDEX_PATH)

with open(CHUNKS_PATH, "rb") as f:
    stored_data = pickle.load(f)

chunks = stored_data["chunks"]
metadata = stored_data["metadata"]


class ChatRequest(BaseModel):
    question: str
    


def retrieve_from_faiss(question: str, top_k: int = 3):
    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = query_embedding.astype("float32")

    scores, indices = faiss_index.search(query_embedding, top_k)

    retrieved_chunks = []
    retrieved_sources = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        retrieved_chunks.append(chunks[idx])
        retrieved_sources.append({
            "score": float(score),
            "source": metadata[idx]["source"],
            "chunk_id": metadata[idx]["chunk_id"]
        })

    return retrieved_chunks, retrieved_sources


import requests

def ask_qwen(question: str, retrieved_chunks):
    context = "\n\n---\n\n".join(retrieved_chunks)

    prompt = f"""
You are a helpful RAG chatbot.

Answer the user question using only the provided context.
If the answer is not present in the context, say:
"I don't know based on the provided documents."

Do not show reasoning steps. Give a direct, polished answer.
Use short paragraphs and Markdown bullet points when listing multiple items.
Use **bold** only for important labels or key terms.
Do not add a Sources section because sources are displayed separately by the interface.

Context:
{context}

Question:
{question}

Answer:
"""

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen3:1.7b",
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False
        }
    )

    response.raise_for_status()
    return response.json()["message"]["content"]


@app.post("/rag-chat")
def rag_chat(request: ChatRequest):
    retrieved_chunks, sources = retrieve_from_faiss(
        question=request.question,
        top_k=3
    )

    answer = ask_qwen(
        question=request.question,
        retrieved_chunks=retrieved_chunks
    )

    return {
        "answer": answer,
        "sources": sources
    }
