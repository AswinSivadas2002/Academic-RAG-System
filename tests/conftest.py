import os

# Fake settings, so tests never use a real LLM or the real Qdrant.
os.environ["LLM_BASE_URL"] = "http://fake-llm/v1"
os.environ["LLM_API_KEY"] = "fake"
os.environ["LLM_MODEL"] = "fake"
os.environ["QDRANT_URL"] = "http://fake-qdrant:6333"
