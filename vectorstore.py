import chromadb
import voyageai
from dotenv import load_dotenv

load_dotenv()

vo = voyageai.Client()
client = chromadb.PersistentClient(path="data/chroma")
collection = client.get_or_create_collection("strategy_lens")

def add_chunks(chunks, author, title):
    batch_size = 50
    i = 0
    while i < len(chunks):
        batch = chunks[i:i + batch_size]
        embeddings = vo.embed(batch, model="voyage-4-large").embeddings
        collection.add(
            ids=[f"{author}_chunk_{i + j}" for j, chunk in enumerate(batch)],
            embeddings=embeddings,
            documents=batch,
            metadatas=[{"author": author, "title": title, "chunk_index": i + j} for j, chunk in enumerate(batch)]
        )
        i += batch_size

def search(query, author, results):
    answers = collection.query(
        query_embeddings=vo.embed(query, model="voyage-4-large").embeddings,
        n_results=results,
        where={"author": author}
    )
    return answers
