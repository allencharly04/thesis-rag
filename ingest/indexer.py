"""Index a folder of PDFs into ChromaDB.

Usage:
    python -m ingest.indexer
    python -m ingest.indexer --rebuild   # wipes the collection first
"""
import argparse
import hashlib
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    PDF_DIR, CHROMA_PATH, COLLECTION_NAME,
    EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
)
from ingest.pdf_loader import extract_pages
from ingest.chunker import chunk_pages


def _doc_id(pdf_path: Path, chunk_index: int) -> str:
    """Stable ID per (file, chunk) so re-indexing is idempotent."""
    file_hash = hashlib.md5(pdf_path.name.encode()).hexdigest()[:8]
    return f"{file_hash}_{chunk_index}"


def build_index(rebuild: bool = False) -> None:
    print(f"PDF source:      {PDF_DIR}")
    print(f"Chroma store:    {CHROMA_PATH}")
    print(f"Embedding model: {EMBED_MODEL}")
    print()

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {PDF_DIR}.")
        print("Drop your thesis + cited papers there, then re-run.")
        return

    print(f"Found {len(pdfs)} PDF(s):")
    for p in pdfs:
        print(f"  - {p.name}")
    print()

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    if rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"Deleted existing collection '{COLLECTION_NAME}'.")
        except Exception:
            pass

    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    # Skip files whose chunks are already present (cheap dedup by ID)
    existing_ids = set(collection.get()["ids"])

    total_added = 0
    for pdf_path in pdfs:
        pages = list(extract_pages(pdf_path))
        if not pages:
            print(f"  ! {pdf_path.name}: no extractable text, skipping")
            continue

        chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)

        ids, docs, metas = [], [], []
        for chunk in chunks:
            cid = _doc_id(pdf_path, chunk.chunk_index)
            if cid in existing_ids:
                continue
            ids.append(cid)
            docs.append(chunk.text)
            metas.append({
                "source": pdf_path.name,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "chunk_index": chunk.chunk_index,
            })

        if not ids:
            print(f"  = {pdf_path.name}: already indexed ({len(chunks)} chunks)")
            continue

        # Embed + insert in batches of 64 for memory safety
        batch = 64
        for i in tqdm(range(0, len(ids), batch),
                      desc=f"  + {pdf_path.name}", leave=False):
            collection.add(
                ids=ids[i:i + batch],
                documents=docs[i:i + batch],
                metadatas=metas[i:i + batch],
            )
        total_added += len(ids)
        print(f"  + {pdf_path.name}: added {len(ids)} chunks")

    print()
    print(f"Done. Added {total_added} new chunks.")
    print(f"Collection size: {collection.count()} chunks total.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Drop the existing collection and re-index from scratch.",
    )
    args = parser.parse_args()
    build_index(rebuild=args.rebuild)
