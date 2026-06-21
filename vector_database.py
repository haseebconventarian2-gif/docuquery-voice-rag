import os
import pickle
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_FOLDER = os.path.join(BASE_DIR, "documents")
INDEX_FOLDER = os.path.join(BASE_DIR, "faiss_index")
INDEX_PATH = os.path.join(INDEX_FOLDER, "docs.index")
CHUNKS_PATH = os.path.join(INDEX_FOLDER, "chunks.pkl")

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def read_pdf_pages(path: str):
    """Extract non-empty text from each PDF page."""
    try:
        reader = PdfReader(path)
    except Exception as exc:
        raise RuntimeError(f"Unable to read PDF: {path}") from exc

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if page_text and page_text.strip():
            pages.append({
                "page": page_number,
                "text": page_text.strip()
            })

    return pages


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    """Split text at natural boundaries while retaining overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def build_faiss_index():
    if not os.path.isdir(DOCS_FOLDER):
        raise FileNotFoundError(
            f"Documents folder not found: {DOCS_FOLDER}. Create it and add PDF files."
        )

    os.makedirs(INDEX_FOLDER, exist_ok=True)

    all_chunks = []
    all_metadata = []

    pdf_files = sorted(
        filename for filename in os.listdir(DOCS_FOLDER)
        if filename.lower().endswith(".pdf")
    )

    if not pdf_files:
        raise ValueError("No PDF files found. Add PDFs inside the documents folder.")

    for filename in pdf_files:
        file_path = os.path.join(DOCS_FOLDER, filename)
        pages = read_pdf_pages(file_path)
        document_chunk_id = 0

        for page_data in pages:
            page_chunks = chunk_text(page_data["text"])

            for page_chunk_id, chunk in enumerate(page_chunks):
                all_chunks.append(chunk)
                all_metadata.append({
                    "source": filename,
                    "page": page_data["page"],
                    "chunk_id": document_chunk_id,
                    "page_chunk_id": page_chunk_id
                })
                document_chunk_id += 1

    if not all_chunks:
        raise ValueError("The PDFs did not contain any extractable text.")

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

    print("FAISS index created successfully.")
    print(f"PDFs indexed: {len(pdf_files)}")
    print(f"Total chunks indexed: {len(all_chunks)}")
    print(f"Embedding dimension: {dimension}")


if __name__ == "__main__":
    build_faiss_index()
