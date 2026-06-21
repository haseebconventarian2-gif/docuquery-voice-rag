<div align="center">

# ✦ DocuQuery Starter

### An open-source, beginner-friendly, on-premises RAG voicebot for PDF documents

DocuQuery Starter is a simple foundation for learning and building Retrieval-Augmented Generation applications. It keeps document storage, vector search, and AI inference within your own machine or private infrastructure.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen-111111?style=for-the-badge&logo=ollama&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-6658E8?style=for-the-badge)
![On-Premises](https://img.shields.io/badge/Deployment-On--Premises-2563EB?style=for-the-badge)
![Beginner Friendly](https://img.shields.io/badge/Level-Beginner_Friendly-22C55E?style=for-the-badge)

[Getting Started](#-getting-started) · [How It Works](#-how-it-works) · [API](#-api-reference) · [Troubleshooting](#-troubleshooting)

</div>

---

## ✨ Features

| Feature | Description |
| --- | --- |
| 📄 PDF knowledge base | Extracts and indexes text from your PDF documents |
| 🔎 Semantic search | Finds relevant passages by meaning instead of exact keywords |
| 🧠 Local AI answers | Uses Qwen through Ollama—no external LLM API required |
| 📚 Source references | Shows the filename, chunk ID, and similarity score |
| 💬 Responsive interface | Includes a polished chat UI for desktop and mobile |
| 🎙️ Voice conversations | Uses faster-whisper for local STT and browser speech synthesis for spoken answers |
| 🔒 Local-first | Documents, embeddings, and model inference remain on your machine |
| 🏢 On-premises | Runs on a local computer or private server without a cloud LLM API |
| 🛠️ Starter architecture | Keeps the code intentionally simple for learning and extension |

> [!NOTE]
> The application is on-premises during normal use. Internet access is only needed initially to install dependencies and download the embedding and Qwen models.

## 🧩 How It Works

1. PDFs are read from the `documents/` folder.
2. Their text is split into overlapping chunks.
3. Each chunk is converted into an embedding with `all-MiniLM-L6-v2`.
4. The embeddings are stored in a FAISS index.
5. A user's question retrieves the three most relevant chunks.
6. Qwen answers using only those retrieved chunks.

```mermaid
flowchart LR
    A[PDF Documents] --> B[Extract Text]
    B --> C[Create Chunks]
    C --> D[Generate Embeddings]
    D --> E[(FAISS Index)]
    Q[User Question] --> F[Query Embedding]
    F --> E
    E --> G[Top 3 Chunks]
    G --> H[Qwen via Ollama]
    Q --> H
    H --> I[Grounded Answer]
    M[Browser Microphone] --> W[faster-whisper STT]
    W --> Q
    I --> T[Browser speechSynthesis]
```

## 📁 Project Structure

```text
chatbot_fiass/
├── documents/             # Source PDF files
├── faiss_index/
│   ├── docs.index         # FAISS vector index
│   └── chunks.pkl         # Text chunks and source metadata
├── index.html             # Chat webpage
├── rag_pipeline.py        # FastAPI server and RAG pipeline
├── requirements.txt       # Python dependencies
├── vector_database.py     # PDF processing and index creation
└── README.md
```

## 🧰 Tech Stack

| Technology | Purpose |
| --- | --- |
| **Sentence Transformers** | Converts text and questions into local embeddings |
| **FAISS** | Stores embeddings and performs similarity search |
| **LangChain Text Splitters** | Splits page text at natural boundaries with overlap |
| **FastAPI** | Provides the web server and chat API |
| **Qwen 3 1.7B** | Generates answers from retrieved context |
| **Ollama** | Runs Qwen locally |
| **faster-whisper** | Transcribes uploaded microphone audio locally |
| **Web Speech API** | Speaks voice-chat answers inside the browser |
| **HTML, CSS & JavaScript** | Powers the chat interface |

## ✅ Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/)
- The Ollama model `qwen3:1.7b`

Python packages:

```text
fastapi
uvicorn
faiss-cpu
langchain-text-splitters
numpy
pydantic
pypdf
requests
sentence-transformers
faster-whisper
python-multipart
```

## 🚀 Getting Started

### 1. Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv chatbotenv
.\chatbotenv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Download the Qwen model

After installing Ollama, run:

```powershell
ollama pull qwen3:1.7b
```

### 4. Add and index your documents

Place PDF files inside the `documents/` folder, then build the index:

```powershell
python vector_database.py
```

This creates:

| File | Contents |
| --- | --- |
| `faiss_index/docs.index` | Searchable vector embeddings |
| `faiss_index/chunks.pkl` | Original chunks and source metadata |

Run this command again whenever PDFs are added, removed, or changed.

### 5. Start Ollama

Make sure Ollama is running:

```powershell
ollama serve
```

### 6. Start the web application

In another terminal:

```powershell
uvicorn rag_pipeline:app --reload
```

If the virtual environment is not activated, run its executable directly:

```powershell
.\chatbotenv\Scripts\uvicorn.exe rag_pipeline:app --reload
```

### 7. Start chatting

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

> [!TIP]
> Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to explore and test the API with FastAPI's interactive documentation.

## 🔌 API Reference

### Ask a question

```http
POST /rag-chat
Content-Type: application/json
```

Request:

```json
{
  "question": "What is the annual leave policy?"
}
```

Response:

```json
{
  "answer": "Employees receive 14 working days of annual leave...",
  "sources": [
    {
      "score": 0.72,
      "source": "company_policy.pdf",
      "page": 1,
      "chunk_id": 0
    }
  ]
}
```

### Ask with your voice

```http
POST /voice-chat
Content-Type: multipart/form-data
```

Upload an audio file using the `file` field. The API response includes the transcription, detected language, grounded answer, and sources. In the web interface, microphone questions receive a spoken-only assistant answer; typed questions receive a text answer.

## 🛠 Troubleshooting

<details>
<summary><strong>The webpage does not open</strong></summary>

<br>

Confirm that Uvicorn is running, then use `http://127.0.0.1:8000` rather than opening `index.html` directly.

</details>

<details>
<summary><strong>The chatbot cannot generate an answer</strong></summary>

<br>

Confirm that Ollama is running and the model is installed:

```powershell
ollama list
```

</details>

<details>
<summary><strong>The FAISS index files are missing</strong></summary>

<br>

Add at least one PDF to `documents/`, then run:

```powershell
python vector_database.py
```

</details>

<details>
<summary><strong>New documents do not appear in answers</strong></summary>

<br>

Rebuild the FAISS index and restart the FastAPI server.

</details>

## ⚙️ Current Configuration

- Only PDF documents are indexed.
- Each PDF page is split at natural text boundaries into chunks of up to 1,000 characters with a 200-character overlap.
- The three closest chunks are sent to Qwen.
- Answers are restricted to the retrieved document context.
- Source filenames, page numbers, chunk IDs, and similarity scores are displayed below answers.

---

<div align="center">

An approachable, on-premises starting point for private and grounded document conversations.

</div>
