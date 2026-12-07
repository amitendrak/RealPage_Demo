"""Run this first: confirms your key and model work."""
from common.llm import MODEL, PROVIDER, get_chat_model

reply = get_chat_model().invoke("Reply with exactly the word: ready")
print(f"Provider: {PROVIDER}  Model: {MODEL}")
print("Model said:", reply.content)
