#!/bin/bash
export PATH=/opt/homebrew/bin:$PATH
D=$VDB
cd $D && [ -d venv ] || uv venv venv --python 3.12
uv pip install --python venv/bin/python faiss-cpu sentence-transformers torch qdrant-client "psycopg[binary]" pgvector chromadb-client pymilvus weaviate-client datasets numpy pandas 2>&1 | tail -3
venv/bin/python -c "import faiss, sentence_transformers, qdrant_client, psycopg, chromadb, pymilvus, weaviate; print('VENV_OK', faiss.__version__, qdrant_client.__version__ if hasattr(qdrant_client,'__version__') else '')"
