"""
Phase 3 - Step 1: Retriever
Queries ChromaDB to retrieve relevant chunks for a given user query.
"""

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings


CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "legal_finance_docs"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_TOP_K = 5


class Retriever:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.client = chromadb.PersistentClient(
            path=CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_collection(COLLECTION_NAME)

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K, source_filter: str = None) -> list[dict]:
        """
        Retrieve top_k relevant chunks for a query.
        Optionally filter by source (e.g. 'SEBI', 'RBI', 'PMLA', 'Banking Regulation Act').
        """
        query_embedding = self.model.encode(query).tolist()

        where_filter = {"source": source_filter} if source_filter else None

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text": doc,
                "source": meta.get("source"),
                "original_file": meta.get("original_file"),
                "chunk_index": meta.get("chunk_index"),
                "similarity_score": round(1 - distance, 4),
            })

        return chunks


if __name__ == "__main__":
    retriever = Retriever()
    query = "What are the penalties for insider trading?"
    results = retriever.retrieve(query, top_k=3)

    print(f"Query: {query}\n")
    for i, r in enumerate(results):
        print(f"Result {i + 1}")
        print(f"Source: {r['source']} | File: {r['original_file']}")
        print(f"Score: {r['similarity_score']}")
        print(f"Text: {r['text'][:200]}")
        print("-" * 50)
