from pathlib import Path


SUPPORTED_EXTENSIONS = {".md", ".txt"}


def load_documents(kb_path: str) -> list[dict]:
    """
    Load Markdown and text files from a knowledge base folder.
    Returns a list of documents with filename and text.
    """
    documents = []
    path = Path(kb_path)

    for file_path in path.rglob("*"):
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        documents.append({
            "source": str(file_path),
            "text": file_path.read_text(encoding="utf-8"),
        })

    return documents


def chunk_documents(documents: list[dict], chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    """
    Split documents into overlapping character-based chunks.
    Simple on purpose for the baseline.
    """
    chunks = []

    step = chunk_size - overlap

    for doc in documents:
        text = doc["text"]
        for start in range(0, len(text), step):
            end = start + chunk_size
            chunks.append({
                "source": doc["source"],
                "text": text[start:end],
            })

    return chunks
