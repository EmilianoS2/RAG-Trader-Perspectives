from rank_bm25 import BM25Okapi

def bm25_index(chunks):
    tokenized_chunks = [chunk.split(" ") for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    return bm25

def bm25_search(query, chunks, bm25, n):
    tokenized_query = query.split(" ")
    docs = bm25.get_top_n(tokenized_query, chunks, n)
    return docs

def rrf_fusion(docs, chunks, k=60):
    scores = {}
    for rank, chunk_id in enumerate(docs):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
    for rank, chunk_id in enumerate(chunks):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)