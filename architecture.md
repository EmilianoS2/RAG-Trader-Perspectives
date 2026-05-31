# Strategy Lens RAG — Architecture Reference

## What Gets Built
Eight components in this order:
1. Document ingestion & PDF parsing
2. Text chunking
3. Vector embeddings + ChromaDB storage
4. Hybrid search (semantic + BM25 + RRF fusion)
5. Query rewriting
6. Cross-encoder re-ranking
7. LLM synthesis layer
8. RAGAS evaluation

---

## Full Query Pipeline
```
User Query
     ↓
Query Rewriting (LLM expands the query for better retrieval)
     ↓
     ├── Semantic Search (ChromaDB vector similarity)
     └── BM25 Keyword Search
          ↓
     RRF Fusion (merges both result lists into one ranked list)
          ↓
     Cross-Encoder Re-ranking (re-scores top candidates for precision)
          ↓
     Top K Chunks passed to LLM
          ↓
     LLM Synthesis (single lens or multi-lens confluence)
          ↓
     Response + RAGAS evaluation logged
```

---

## Full Ingestion Pipeline
```
Raw PDF / Text file
     ↓
PDF parsing (pypdf extracts raw text)
     ↓
Text chunking (split into overlapping chunks)
     ↓
Generate embedding per chunk (Claude API)
     ↓
Store chunks + embeddings in ChromaDB
     ↓
Store metadata in SQLite (author, title, chunk_index)
```

---

## 1. Document Ingestion (ingest.py)

Parses raw documents and prepares them for storage.

**Supported formats:**
- PDF → `pypdf` extracts text page by page
- Plain text / markdown → read directly
- Web content → `beautifulsoup4` strips HTML

**Authors and suggested sources:**
- ICT: exported YouTube transcripts, forum posts, free PDF writeups
- Warren Buffett: Berkshire shareholder letters (free, public PDFs)
- Larry Williams: "Long-Term Secrets to Short-Term Trading"
- Mark Minervini: "Trade Like a Stock Market Wizard"
- Leopold Aschenbrenner: "Situational Awareness" essay (free PDF)

---

## 2. Text Chunking (chunking.py)

Splits extracted text into retrievable pieces.

**Rules:**
- Target chunk size: 400-600 tokens
- Overlap between chunks: 50-75 tokens (prevents cutting a concept in half)
- Each chunk tagged with: source_id, author, title, chapter, chunk_index

**Why overlap matters:**
A concept that starts at the end of one chunk and continues into the next
would be lost without overlap. The overlap window ensures no idea gets split.

---

## 3. ChromaDB Storage (vectorstore.py)

ChromaDB replaces the previous SQLite embedding storage.
It is a dedicated vector database — purpose-built for storing and searching embeddings.

**What ChromaDB stores per chunk:**
- The embedding (vector)
- The raw text content
- Metadata: author, title, chunk_index, chapter

**Why ChromaDB instead of SQLite + numpy:**
SQLite stores embeddings as raw bytes and requires loading everything into memory
to search. ChromaDB indexes embeddings for fast approximate nearest-neighbor search
at scale — much faster when the document library grows large.

**SQLite is still used for:**
- Source metadata (authors, titles, asset class, strategy type)
- Query logs and RAGAS evaluation scores

```python
import chromadb

client = chromadb.PersistentClient(path="data/chroma")
collection = client.get_or_create_collection("strategy_lens")

# Add a chunk
collection.add(
    ids=["chunk_001"],
    embeddings=[[0.1, 0.2, ...]],
    documents=["raw chunk text"],
    metadatas=[{"author": "ICT", "title": "Mentorship Series"}]
)

# Query
results = collection.query(
    query_embeddings=[query_vector],
    n_results=10,
    where={"author": "ICT"}   # author filter
)
```

---

## 4. Hybrid Search (retrieval.py)

Two search methods run in parallel and their results are merged.

### Semantic Search
Embeds the query and finds chunks with the most similar meaning.
Good at: conceptual questions, paraphrased ideas, abstract topics.
Weak at: exact terms, names, specific numbers.

### BM25 Keyword Search
Classic information retrieval algorithm. Scores chunks by keyword frequency
and rarity across the corpus — similar to how search engines worked before ML.
Good at: exact terms, proper nouns, specific phrases.
Weak at: semantic similarity, paraphrasing.

### RRF Fusion (Reciprocal Rank Fusion)
Merges the two ranked lists into one without needing to know the scores —
only the ranks matter. A chunk that ranks highly in both lists scores very well.

```python
def rrf_fusion(semantic_results, bm25_results, k=60):
    scores = {}
    for rank, chunk_id in enumerate(semantic_results):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
    for rank, chunk_id in enumerate(bm25_results):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)
```

---

## 5. Query Rewriting (rewrite.py)

Before retrieval runs, the LLM rewrites the user's query to improve results.

**Why:** Users ask short, vague questions. The source material uses specific terminology.
Rewriting bridges that gap.

**Example:**
```
Original:  "What does ICT think about entries?"
Rewritten: "ICT order block entry model, fair value gap entry confirmation,
            optimal trade entry OTE, institutional entry techniques"
```

Both the original and rewritten queries are run through retrieval.
Results are merged before re-ranking.

---

## 6. Cross-Encoder Re-ranking (rerank.py)

After retrieval returns the top 20-30 candidates, a cross-encoder re-scores them.

**Why:** The embedding-based retrieval finds candidates quickly but imprecisely.
The cross-encoder reads the query and each chunk together and scores their
relevance more accurately — but is too slow to run on the entire corpus.
Running it only on the top candidates combines speed and precision.

**Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (free, runs locally via HuggingFace)

```python
from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
scores = model.predict([(query, chunk) for chunk in candidates])
reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
top_k = [chunk for chunk, score in reranked[:5]]
```

---

## 7. LLM Synthesis (synthesis.py)

Top K re-ranked chunks are passed to Claude for synthesis.

**Single lens query:**
```
System: "You are reasoning exclusively through the lens of [AUTHOR].
         Use only the provided source material. Do not blend in outside knowledge.
         If the source material does not address the question, say so."

User: [query] + [retrieved chunks with attribution]
```

**Multi-lens confluence query:**
Run full pipeline separately per author → synthesize each independently → combine:
```
ICT:       [ICT-only synthesis]
Buffett:   [Buffett-only synthesis]
Williams:  [Williams-only synthesis]

CONFLUENCE: Where frameworks agree, where they diverge, and why.
```

---

## 8. RAGAS Evaluation (evaluate.py)

RAGAS measures how well the RAG pipeline is performing across four metrics:

| Metric | What it measures |
|--------|-----------------|
| Faithfulness | Does the answer stick to the retrieved chunks, or hallucinate? |
| Answer Relevance | Does the answer actually address the question asked? |
| Context Precision | Are the retrieved chunks relevant, or is there noise? |
| Context Recall | Did retrieval find all the chunks needed to answer fully? |

**How it works:**
RAGAS requires a test set — a list of questions with known correct answers.
It runs each question through the pipeline, scores the output, and logs the result.

**Building the test set (testset.py):**
```python
test_cases = [
    {
        "question": "What does ICT say about fair value gaps?",
        "ground_truth": "ICT defines a fair value gap as..."
    },
    ...
]
```

**Running evaluation:**
```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

results = evaluate(dataset, metrics=[faithfulness, answer_relevancy,
                                      context_precision, context_recall])
```

**Logging scores to SQLite:**
Every evaluation run is stored with a timestamp so you can compare
performance before and after changing chunking size, K value, or reranking.

---

## Build Order
1. `ingest.py` + `chunking.py` — parse documents, split into chunks
2. `vectorstore.py` — store chunks in ChromaDB
3. `retrieval.py` — semantic search via ChromaDB + BM25 keyword search
4. `rewrite.py` — query rewriting with LLM
5. `retrieval.py` (update) — add RRF fusion of semantic + BM25 results
6. `rerank.py` — cross-encoder re-ranking of fused results
7. `synthesis.py` — LLM synthesis, single and multi-lens
8. `evaluate.py` + `testset.py` — RAGAS evaluation and score logging
9. `main.py` — CLI to wire everything together

---

## Project Structure
```
strategy-lens/
├── data/
│   ├── documents/          # Raw PDFs and text files
│   ├── chroma/             # ChromaDB persistent storage
│   └── strategy_lens.db    # SQLite for metadata and eval logs
├── src/
│   ├── ingest.py           # PDF parsing and text extraction
│   ├── chunking.py         # Text chunking with overlap
│   ├── vectorstore.py      # ChromaDB storage and retrieval
│   ├── retrieval.py        # Hybrid search + RRF fusion
│   ├── rewrite.py          # Query rewriting
│   ├── rerank.py           # Cross-encoder re-ranking
│   ├── synthesis.py        # LLM synthesis layer
│   ├── evaluate.py         # RAGAS evaluation runner
│   ├── testset.py          # Test question set
│   └── main.py             # CLI entry point
├── requirements.txt
├── README.md
├── ARCHITECTURE.md
└── CLAUDE.md
```

---

## Stack
- `pypdf` — PDF text extraction
- `chromadb` — vector storage and semantic search
- `rank_bm25` — BM25 keyword search
- `sentence-transformers` — cross-encoder re-ranking
- `anthropic` — embeddings and LLM synthesis
- `ragas` — retrieval evaluation metrics
- `sqlite3` — metadata and evaluation logging
- `langchain` (optional) — text splitting utilities, BM25 wrapper

## Requirements File
```
anthropic
chromadb
pypdf
rank-bm25
sentence-transformers
ragas
langchain
beautifulsoup4
numpy
```