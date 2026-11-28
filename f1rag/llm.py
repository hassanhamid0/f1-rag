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


def reasoning_options() -> dict:
    """Optional reasoning effort for reasoning models such as gpt-oss ('low' | 'medium' | 'high').

    These models "think" in hidden tokens before answering. Lower effort means fewer tokens
    (faster, and more questions fit in a free tier's daily cap), possibly at some cost in
    quality, which is what the evals are for. Unset means the provider's default.
    """
    effort = os.getenv("LLM_REASONING_EFFORT")
    return {"reasoning_effort": effort} if effort else {}
