# Strategy Lens

A RAG system that lets you query trading frameworks independently or in combination. Ask a question, get an answer filtered through the lens of ICT, Buffett, Williams, Minervini, or Aschenbrenner — or all five at once, with a synthesis of where they agree and disagree.

## How It Works

1. **Ingest** — PDFs are parsed, chunked, embedded via Voyage AI, and stored in ChromaDB
2. **Query rewrite** — your question is expanded for better semantic retrieval
3. **Hybrid search** — ChromaDB (semantic) + BM25 (keyword) results are fused via RRF
4. **Rerank** — a cross-encoder re-scores the fused results
5. **Synthesis** — Claude answers through the specified author's lens using only the retrieved chunks
6. **Multi-lens** — council() runs synthesis per author, confluence() summarizes agreements and contradictions

## Setup

**Install dependencies:**
```
pip install anthropic voyageai chromadb rank_bm25 sentence-transformers pypdf ragas litellm python-dotenv
```

**Environment variables** — create a `.env` file in the project root:
```
ANTHROPIC_API_KEY=your_key
VOYAGE_API_KEY=your_key
```

## Ingesting Documents

Place PDFs in `strategy-lens/documents/`, then edit `chunking.py` to point at your file and set the author/title, then run:

```
python strategy-lens/src/chunking.py
```

Supported authors: `ICT`, `Buffett`, `Williams`, `Minervini`, `Aschenbrenner`

## Running the CLI

```
python main.py
```

You'll be prompted for:
- **Query** — your question (e.g. `How do I identify a valid entry?`)
- **Author** — one of the five authors above, or `all` for the full council

## Running Evaluation

```
python evaluate.py
```

Scores each test case in `testset.py` against four RAGAS metrics: Faithfulness, Answer Relevancy, Context Precision, and Context Recall.

## Project Structure

```
main.py           — CLI entry point
rewrite.py        — query expansion
vectorstore.py    — ChromaDB storage and search
retrieval.py      — BM25 indexing and RRF fusion
rerank.py         — cross-encoder reranking
synthesis.py      — LLM synthesis (single lens, council, confluence)
evaluate.py       — RAGAS evaluation pipeline
testset.py        — evaluation test cases
strategy-lens/
  src/
    ingest.py     — PDF parsing
    chunking.py   — text chunking and ingestion
  documents/      — source PDFs
data/
  chroma/         — vector store
  strategy_lens.db — metadata store
```
