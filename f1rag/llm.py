"""LLM client. Uses the OpenAI-compatible API format, which Groq, Gemini and many others
support, so switching provider is a config change (LLM_BASE_URL, LLM_MODEL), not a code change.
"""

import os
from functools import lru_cache

from openai import OpenAI

from f1rag.config import require_env

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"


@lru_cache(maxsize=1)
def client() -> OpenAI:
    # max_retries: the SDK automatically waits and retries on rate limits (HTTP 429),
    # which free tiers hit often.
    return OpenAI(api_key=require_env("LLM_API_KEY"),
                  base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL), max_retries=5)


def model_name() -> str:
    return os.getenv("LLM_MODEL", DEFAULT_MODEL)
