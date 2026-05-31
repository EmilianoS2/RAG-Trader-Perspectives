from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic()

def synthesis(query, top_k, author):
    messages = client.messages.create(
        system=f"You are reasoning exclusively through the lens of {author}. Use only the provided source material. Do not blend in outside knowledge. If the source material does not address the question, say so.",
        max_tokens=1024,
        model="claude-haiku-4-5-20251001",
        messages=[{
            "role": "user",
            "content": f"{query}, {"\n".join(top_k)}"
        }],
    )
    return messages.content[0].text

def council(query, author_dict):
    results = {}
    for auth in author_dict:
        messages = client.messages.create(
            system=f"You are reasoning exclusively through the lens of {auth}. Use only the provided source material. Do not blend in outside knowledge. If the source material does not address the question, say so.",
            max_tokens=1024,
            model="claude-haiku-4-5-20251001",
            messages=[{
                "role": "user",
                "content": f"{query}, {"\n".join(author_dict[auth])}"
            }],
        )
        results[auth] = messages.content[0].text
    return results

def confluence(query, results):
    messages = client.messages.create(
        system=f"analyze responses, identify how they apply to the query. Note contradictions and agreements between lenses.",
        max_tokens=1024,
        model="claude-haiku-4-5-20251001",
        messages=[{
            "role": "user",
            "content": f"this is the query <query>{query},</query> what do the results say? <results>{results}</results>"
            }],
    )
    return messages.content[0].text
