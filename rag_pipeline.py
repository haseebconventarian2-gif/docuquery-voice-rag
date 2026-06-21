import os
import pickle
import tempfile

import faiss
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from starlette.concurrency import run_in_threadpool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, "faiss_index", "docs.index")
CHUNKS_PATH = os.path.join(BASE_DIR, "faiss_index", "chunks.pkl")
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen3:1.7b"
MAX_AUDIO_BYTES = 15 * 1024 * 1024
ALLOWED_AUDIO_SUFFIXES = {".webm", ".wav", ".mp3", ".m4a", ".ogg", ".mp4"}

app = FastAPI(title="DocuQuery Starter")

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
stt_model = WhisperModel("tiny", device="cpu", compute_type="int8")

faiss_index = faiss.read_index(INDEX_PATH)
with open(CHUNKS_PATH, "rb") as file_handle:
    stored_data = pickle.load(file_handle)

chunks = stored_data["chunks"]
metadata = stored_data["metadata"]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@app.get("/", include_in_schema=False)
def chat_page():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


def retrieve_from_faiss(question: str, top_k: int = 3):
    query_embedding = embedding_model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, indices = faiss_index.search(query_embedding, top_k)
    retrieved_chunks = []
    retrieved_sources = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        retrieved_chunks.append(chunks[idx])
        retrieved_sources.append(
            {
                "score": float(score),
                "source": metadata[idx]["source"],
                "page": metadata[idx].get("page"),
                "chunk_id": metadata[idx]["chunk_id"],
            }
        )
    return retrieved_chunks, retrieved_sources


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
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            timeout=(5, 180),
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
    except (requests.RequestException, KeyError, ValueError) as exc:
        raise RuntimeError("Ollama could not generate an answer.") from exc


def answer_question(question: str):
    cleaned_question = question.strip()
    retrieved_chunks, sources = retrieve_from_faiss(cleaned_question, top_k=3)
    return ask_qwen(cleaned_question, retrieved_chunks), sources


def transcribe_audio(audio_path: str):
    segments, info = stt_model.transcribe(
        audio_path, beam_size=1, language=None, vad_filter=True
    )
    transcription = " ".join(segment.text.strip() for segment in segments).strip()
    return transcription, info.language


@app.post("/rag-chat")
async def rag_chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be blank.")
    try:
        answer, sources = await run_in_threadpool(answer_question, request.question)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"answer": answer, "sources": sources}


@app.post("/voice-chat")
async def voice_chat(file: UploadFile = File(...)):
    content_type = (file.content_type or "").lower()
    if not (
        content_type.startswith("audio/")
        or content_type in {"video/webm", "application/octet-stream"}
    ):
        raise HTTPException(status_code=415, detail="Upload a supported audio file.")

    suffix = os.path.splitext(file.filename or "audio.webm")[1].lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        suffix = ".webm"

    temp_audio_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
            temp_audio_path = temp_audio.name
            total_bytes = 0
            while audio_chunk := await file.read(1024 * 1024):
                total_bytes += len(audio_chunk)
                if total_bytes > MAX_AUDIO_BYTES:
                    raise HTTPException(413, "Audio must be smaller than 15 MB.")
                temp_audio.write(audio_chunk)

        if total_bytes == 0:
            raise HTTPException(400, "The audio file is empty.")

        try:
            question, language = await run_in_threadpool(transcribe_audio, temp_audio_path)
        except Exception as exc:
            raise HTTPException(422, "The audio could not be transcribed.") from exc

        if not question:
            return {
                "transcription": "",
                "language": language,
                "answer": "I could not understand the audio. Please try again.",
                "sources": [],
            }

        try:
            answer, sources = await run_in_threadpool(answer_question, question)
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return {
            "transcription": question,
            "language": language,
            "answer": answer,
            "sources": sources,
        }
    finally:
        await file.close()
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)
