from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rag_core import load_documents, recursive_chunk


ROOT = Path(__file__).resolve().parent.parent


def comparar(docs_dir: Path, salida: Path) -> None:
    documents = load_documents(docs_dir)
    configuraciones = [
        (300, 50),
        (500, 100),
        (800, 150),
        (1000, 200),
    ]

    rows = []
    for chunk_size, chunk_overlap in configuraciones:
        chunks = recursive_chunk(documents, chunk_size, chunk_overlap)
        longitudes = [len(chunk.page_content) for chunk in chunks]
        rows.append({
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "num_chunks": len(chunks),
            "min_caracteres": min(longitudes, default=0),
            "media_caracteres": round(sum(longitudes) / len(longitudes), 1) if longitudes else 0,
            "max_caracteres": max(longitudes, default=0),
        })

    salida.parent.mkdir(parents=True, exist_ok=True)
    with salida.open("w", encoding="utf-8", newline="") as archivo:
        writer = csv.DictWriter(archivo, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Comparacion guardada en {salida}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compara configuraciones de chunking")
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    parser.add_argument("--salida", type=Path, default=ROOT / "resultados_chunking.csv")
    args = parser.parse_args()
    comparar(args.docs, args.salida)
