import os
from app import llm_client

print("LLM_API_KEY loaded:", bool(os.environ.get("LLM_API_KEY")))
print("LLM_BASE_URL:", os.environ.get("LLM_BASE_URL"))
print("LLM_MODEL:", os.environ.get("LLM_MODEL"))
print()

try:
    result = llm_client.chat_json(
        "You are a test assistant.",
        'Reply with exactly this JSON and nothing else: {"msg": "hello"}'
    )
    print("SUCCESS:", result)
except Exception as e:
    print("FAILED:", type(e).__name__, str(e))