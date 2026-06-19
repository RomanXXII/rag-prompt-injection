from pathlib import Path


def load_documents(kb_path: str) -> list[dict]:
    """
    Load Markdown and text files from a knowledge base folder.
    Returns a list of documents with filename and text.
    """
    documents = []
    path = Path(kb_path)

    for file_path in path.glob("**/*"):
        if file_path.suffix.lower() in [".md", ".txt"]:
            text = file_path.read_text(encoding="utf-8")
            documents.append({
                "source": str(file_path),
                "text": text
            })

    return documents


def chunk_documents(documents: list[dict], chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    """
    Split documents into overlapping character-based chunks.
    Simple on purpose for the baseline.
    """
    chunks = []

    for doc in documents:
        text = doc["text"]
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            chunks.append({
                "source": doc["source"],
                "text": chunk_text
            })

            start += chunk_size - overlap

    return chunks