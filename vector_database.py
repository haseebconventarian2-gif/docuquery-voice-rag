import os
import pickle
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DOCS_FOLDER = "documents"
INDEX_FOLDER = "faiss_index"
INDEX_PATH = os.path.join(INDEX_FOLDER, "docs.index")
CHUNKS_PATH = os.path.join(INDEX_FOLDER, "chunks.pkl")

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


def build_faiss_index():
    os.makedirs(INDEX_FOLDER, exist_ok=True)

    all_chunks = []
    all_metadata = []

    for filename in os.listdir(DOCS_FOLDER):
        file_path = os.path.join(DOCS_FOLDER, filename)

        if filename.lower().endswith(".pdf"):
            text = read_pdf(file_path)
        else:
            continue

        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadata.append({
                "source": filename,
                "chunk_id": i
            })

    if not all_chunks:
        raise ValueError("No document chunks found. Add PDFs inside the documents folder.")

    embeddings = embedding_model.encode(
        all_chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = embeddings.astype("float32")

    dimension = embeddings.shape[1]

    # IndexFlatIP uses inner product.
    # With normalized embeddings, inner product behaves like cosine similarity.
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)

    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(
            {
                "chunks": all_chunks,
                "metadata": all_metadata
            },
            f
        )

    print(f"FAISS index created successfully.")
    print(f"Total chunks indexed: {len(all_chunks)}")
    print(f"Embedding dimension: {dimension}")


if __name__ == "__main__":
    build_faiss_index()