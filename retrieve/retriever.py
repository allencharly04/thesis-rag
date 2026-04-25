"""Retrieve relevant chunks from ChromaDB for a query."""
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import CHROMA_PATH, COLLECTION_NAME, EMBED_MODEL, TOP_K


@dataclass
class RetrievedChunk:
    text: str
    source: str
    page_start: int
    page_end: int
    distance: float  # lower = closer (cosine distance)

    @property
    def citation(self) -> str:
        if self.page_start == self.page_end:
            return f"{self.source} (p. {self.page_start})"
        return f"{self.source} (pp. {self.page_start}-{self.page_end})"


class Retriever:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def search(self, query: str, k: int = TOP_K) -> list[RetrievedChunk]:
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=min(k, self.collection.count()),
        )

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        return [
            RetrievedChunk(
                text=doc,
                source=meta["source"],
                page_start=meta["page_start"],
                page_end=meta["page_end"],
                distance=dist,
            )
            for doc, meta, dist in zip(docs, metas, dists)
        ]
