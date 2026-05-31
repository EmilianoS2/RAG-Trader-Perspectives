from ingest import extract_text
import sys
sys.path.append('b:/VSCode/All-Traders')
from vectorstore import add_chunks


def chunking(pdf):
    chunk_size = 2000
    chunks = []
    i = 0
    while i < len(pdf):
        chunks.append(pdf[i: i + chunk_size])
        ## one chunk
        i += 1800
    return chunks

text = extract_text("strategy-lens/documents/TheWarrenBuffettMethod.pdf")

print(add_chunks(chunks=chunking(text), author="Buffett", title="The Warren Buffett Way"))