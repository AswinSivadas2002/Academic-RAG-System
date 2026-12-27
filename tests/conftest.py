import os

# Fake settings, so tests never use a real LLM, the real Qdrant or Langfuse.
os.environ["LLM_BASE_URL"] = "http://fake-llm/v1"
os.environ["LLM_API_KEY"] = "fake"
os.environ["LLM_MODEL"] = "fake"
os.environ["QDRANT_URL"] = "http://fake-qdrant:6333"
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
