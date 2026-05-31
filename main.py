import pyarrow.dataset  # load before torch to avoid a Windows DLL conflict (segfault)
from rewrite import rewrite
from retrieval import bm25_index, bm25_search, rrf_fusion
from synthesis import synthesis, council, confluence
from vectorstore import search
from rerank import rerank

authors = ["ICT", "Buffett", "Aschenbrenner", "Minervini", "Williams"]

def main(query: str, author):
    question = rewrite(query)
    author_dict = {}
    if author == "all":
        for auth in authors:
            contexts = search(query=question, author=auth, results=5)
            bm25 = bm25_index(chunks=contexts['documents'][0])
            docs = bm25_search(query=question, chunks=contexts['documents'][0], bm25=bm25, n=5)
            fuse = rrf_fusion(docs=docs, chunks=contexts['documents'][0], k=60)
            top_k = rerank(query=question, candidates=fuse, k=5)
            author_dict[auth] = top_k
        results = council(query=question, author_dict=author_dict)
        answer = confluence(query=question, results=results)
    else: 
        contexts = search(query=question, author=author, results=5)
        bm25 = bm25_index(chunks=contexts['documents'][0])
        docs = bm25_search(query=question, chunks=contexts['documents'][0], bm25=bm25, n=5)
        fuse = rrf_fusion(docs=docs, chunks=contexts['documents'][0], k=60)
        top_k = rerank(query=question, candidates=fuse, k=5)
        answer = synthesis(query=question, top_k=top_k, author=author)
    return answer

if __name__ == "__main__":
    query = input("Query: ")
    author = input("Author (specific or all): ")
    print(main(query=query, author=author))