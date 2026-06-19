from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfRetriever:
    """
    Simple TF-IDF retriever.
    This avoids embeddings for the first baseline version.
    """

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.chunk_texts = [chunk["text"] for chunk in chunks]
        self.chunk_vectors = self.vectorizer.fit_transform(self.chunk_texts)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.chunk_vectors).flatten()

        top_indices = similarities.argsort()[::-1][:top_k]

        results = []
        for index in top_indices:
            results.append({
                "source": self.chunks[index]["source"],
                "text": self.chunks[index]["text"],
                "score": float(similarities[index])
            })

        return results