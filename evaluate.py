import asyncio
import os
import sys
from unittest.mock import MagicMock
sys.modules['langchain_community.chat_models.vertexai'] = MagicMock()
sys.modules['langchain_community.llms.vertexai'] = MagicMock()

from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecisionWithReference, ContextRecall
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory
from testset import test_set
from retrieval import bm25_search, bm25_index, rrf_fusion
from vectorstore import search
from synthesis import synthesis
from anthropic import AsyncAnthropic
from dotenv import load_dotenv

load_dotenv()

llm = llm_factory("claude-haiku-4-5-20251001", provider="anthropic", client=AsyncAnthropic(), max_tokens=8192)
llm.model_args.pop("top_p", None)
embeddings = embedding_factory("litellm", model="voyage/voyage-4-large", api_key=os.getenv("VOYAGE_API_KEY"))


def build_samples():
    samples = []
    for data in test_set:
        question = data['question']
        author = data['author']
        contexts = search(query=question, author=author, results=5)
        bm25 = bm25_index(chunks=contexts['documents'][0])
        docs = bm25_search(query=question, chunks=contexts['documents'][0], bm25=bm25, n=5)
        top_k = rrf_fusion(docs=docs, chunks=contexts['documents'][0], k=60)
        answer = synthesis(query=question, top_k=top_k, author=author)
        samples.append({
            'user_input': question,
            'response': answer,
            'retrieved_contexts': contexts['documents'][0],
            'reference': data['answer']
        })
    return samples


async def run_evaluation():
    samples = build_samples()

    metrics = {
        'faithfulness': (
            Faithfulness(llm=llm),
            [{'user_input': s['user_input'], 'response': s['response'], 'retrieved_contexts': s['retrieved_contexts']} for s in samples]
        ),
        'answer_relevancy': (
            AnswerRelevancy(llm=llm, embeddings=embeddings),
            [{'user_input': s['user_input'], 'response': s['response']} for s in samples]
        ),
        'context_precision': (
            ContextPrecisionWithReference(llm=llm),
            [{'user_input': s['user_input'], 'reference': s['reference'], 'retrieved_contexts': s['retrieved_contexts']} for s in samples]
        ),
        'context_recall': (
            ContextRecall(llm=llm),
            [{'user_input': s['user_input'], 'retrieved_contexts': s['retrieved_contexts'], 'reference': s['reference']} for s in samples]
        ),
    }

    results = {}
    for name, (metric, inputs) in metrics.items():
        scores = await metric.abatch_score(inputs)
        results[name] = [round(s.value, 3) for s in scores]

    return results


print(asyncio.run(run_evaluation()))
