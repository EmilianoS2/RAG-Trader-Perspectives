# Strategy Lens RAG System

## Goal
Query multiple trading frameworks (ICT, Buffett, Williams, Minervini, Aschenbrenner)
independently or in combination. Surface confluence and divergence across lenses.

## Stack
- `anthropic` — embeddings and LLM synthesis
- `chromadb` — vector storage and semantic search
- `rank_bm25` — keyword search
- `sentence-transformers` — cross-encoder re-ranking
- `pypdf` — PDF parsing
- `ragas` — retrieval evaluation
- `sqlite3` — metadata and eval logging

## Key Files
See ARCHITECTURE.md for full pipeline, component specs, and build order.

## Constraints
- Jig is learning RAG, vector search, and evaluation through this project
- Explain every new concept before implementation — this is first exposure territory
- One component at a time, validate before connecting the next
- Flag retrieval quality issues before touching synthesis