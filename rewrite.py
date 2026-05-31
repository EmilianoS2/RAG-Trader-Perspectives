from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic()

def rewrite(query):
    message = client.messages.create(
        system="you are a query rewriter. Your job is to take a user's query and expand upon it so it can be more effectively search for. ex: user - What does ICT think about entries?, your rewrite - ICT order block entry model, fair value gap entry confirmation, optimal trade entry OTE, institutional entry techniques",
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": f"rewrite this query - {query}"
        }],
        model="claude-haiku-4-5-20251001"
    )
    return message.content[0].text
