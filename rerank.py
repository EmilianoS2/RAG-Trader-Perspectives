import os
os.environ["HF_HUB_OFFLINE"] = "1"

from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query, candidates, k):
    scores = model.predict([(query, chunk) for chunk in candidates])
    reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    top_k = [chunk for chunk, score in reranked[:k]]
    return top_k