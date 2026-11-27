# Tarea RAG

Proyecto base para construir un sistema RAG sobre documentos locales en PDF, DOCX, TXT y Markdown.

La temática inicial propuesta es el **uso sostenible del Parque Natural de Fragas do Eume**. Los documentos son breves y están pensados para experimentar con chunking, embeddings y recuperación.

## Estructura prevista

```text
tarea-rag/
├── docs/              # Colección de documentos de ejemplo
├── src/               # Carga, chunking, indexado y chat RAG
├── notebooks/         # Cuaderno de experimentación
├── capturas/          # Capturas del chat y PDF explicativo
├── requirements.txt
└── .env.example
```

## Puesta en marcha

```bash
cd /home/estevoariasgarcia/code/tarea-rag
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python src/generar_documentos.py
.venv/bin/python src/comparar_chunks.py
.venv/bin/python src/indexar.py --chunk-size 500 --chunk-overlap 100
```

Chat con Ollama:

```bash
.venv/bin/python src/chat.py --provider ollama --llm-model llama3.2
```

Chat con Gemini: copia `.env.example` a `.env`, sustituye `tu_token_del_proxy` por tu clave y ejecuta:

```bash
.venv/bin/python src/chat.py --provider gemini --llm-model gemini-3.5-flash
```

## Primera comparación de chunking

El comparador produce `resultados_chunking.csv`. Con los documentos iniciales obtuvo:

| Chunk | Solapamiento | Chunks |
|---:|---:|---:|
| 300 | 50 | 10 |
| 500 | 100 | 7 |
| 800 | 150 | 4 |
| 1000 | 200 | 4 |

El tamaño definitivo se elegirá después de probar las respuestas y revisar el contexto recuperado.
