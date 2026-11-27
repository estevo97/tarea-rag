from __future__ import annotations

import argparse
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from rag_core import load_documents, recursive_chunk


ROOT = Path(__file__).resolve().parent.parent


def indexar(docs_dir: Path, chroma_dir: Path, collection_name: str, chunk_size: int,
           chunk_overlap: int, model_name: str) -> int:
    documents = load_documents(docs_dir)
    chunks = recursive_chunk(documents, chunk_size, chunk_overlap)
    if not chunks:
        raise RuntimeError("No se encontraron documentos con contenido util")

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        [chunk.page_content for chunk in chunks],
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    client = chromadb.PersistentClient(path=str(chroma_dir))
    existing = {collection.name for collection in client.list_collections()}
    if collection_name in existing:
        client.delete_collection(collection_name)

    collection = client.create_collection(collection_name, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[f"{collection_name}-{index}" for index in range(len(chunks))],
        embeddings=embeddings.tolist(),
        documents=[chunk.page_content for chunk in chunks],
        metadatas=[{
            "source": chunk.metadata.get("source", "desconocida"),
            "page": chunk.metadata.get("page", 0),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        } for chunk in chunks],
    )
    print(f"Indexados {len(chunks)} chunks en '{collection_name}'")
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexa documentos en ChromaDB")
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    parser.add_argument("--chroma", type=Path, default=ROOT / "chroma")
    parser.add_argument("--collection", default="rag_demo")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    parser.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    args = parser.parse_args()

    indexar(args.docs, args.chroma, args.collection, args.chunk_size, args.chunk_overlap, args.model)
