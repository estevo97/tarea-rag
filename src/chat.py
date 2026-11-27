from __future__ import annotations

import argparse
import os
from pathlib import Path

import chromadb
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def embed_query(model: SentenceTransformer, question: str) -> list[float]:
    return model.encode([question], normalize_embeddings=True)[0].tolist()


def retrieve(collection, model: SentenceTransformer, question: str, k: int,
             min_similarity: float) -> list[dict]:
    result = collection.query(
        query_embeddings=[embed_query(model, question)],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for document, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        similarity = 1.0 - float(distance)
        if similarity >= min_similarity:
            hits.append({"text": document, "metadata": metadata, "similarity": similarity})
    return hits


def build_prompt(question: str, hits: list[dict]) -> str:
    if not hits:
        return "Responde exactamente: 'No tengo suficiente informacion en los documentos.'"

    context = "\n\n".join(
        f"Fuente: {hit['metadata'].get('source', 'desconocida')}\n{hit['text']}"
        for hit in hits
    )
    return (
        "Responde usando solamente el contexto siguiente. Si la respuesta no aparece, "
        "di exactamente 'No tengo suficiente informacion en los documentos.'.\n\n"
        f"CONTEXTO:\n{context}\n\nPREGUNTA:\n{question}\n\nRESPUESTA:"
    )


def call_ollama(prompt: str, model: str, host: str) -> str:
    response = requests.post(
        f"{host.rstrip('/')}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def call_gemini(prompt: str, model: str) -> str:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    base_url = os.getenv("GOOGLE_GEMINI_BASE_URL")
    if not api_key:
        raise RuntimeError("Define GOOGLE_API_KEY en el archivo .env")

    from google import genai
    from google.genai import types

    http_options = types.HttpOptions(baseUrl=base_url) if base_url else None
    client = genai.Client(api_key=api_key, http_options=http_options)
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text.strip()


def answer(question: str, collection, embedding_model: SentenceTransformer,
           provider: str, llm_model: str, ollama_host: str, k: int,
           min_similarity: float) -> str:
    hits = retrieve(collection, embedding_model, question, k, min_similarity)
    prompt = build_prompt(question, hits)

    if provider == "ollama":
        return call_ollama(prompt, llm_model, ollama_host)
    return call_gemini(prompt, llm_model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat RAG sobre documentos locales")
    parser.add_argument("--chroma", type=Path, default=ROOT / "chroma")
    parser.add_argument("--collection", default="rag_demo")
    parser.add_argument("--embedding-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--provider", choices=["ollama", "gemini"], default="ollama")
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--min-similarity", type=float, default=0.30)
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=str(args.chroma))
    collection = client.get_collection(args.collection)
    embedding_model = SentenceTransformer(args.embedding_model)

    if args.llm_model:
        llm_model = args.llm_model
    elif args.provider == "gemini":
        llm_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
    else:
        llm_model = "llama3.2"

    print(f"Chat RAG listo ({args.provider}: {llm_model}). Escribe 'salir' para terminar.")
    while True:
        question = input("Pregunta: ").strip()
        if question.lower() in {"salir", "exit", "quit"}:
            break
        if not question:
            continue
        print(answer(question, collection, embedding_model, args.provider,
                     llm_model, args.ollama_host, args.k, args.min_similarity))


if __name__ == "__main__":
    main()
