import logging
from typing import List, Dict, Any

import ollama


logger = logging.getLogger("aquatic_species.llm")


def ask_llama(
    messages: List[Dict[str, Any]],
    model: str = "llama3.1:8b",
    temperature: float = 0.15,
) -> Dict[str, Any]:
    """
    Small wrapper around the Ollama chat endpoint.

    Returns the full response dict so callers can inspect metadata, while
    the `message["content"]` field contains the model text output.
    """
    try:
        response = ollama.chat(
            model=model,
            messages=messages,
            options={"temperature": temperature},
        )
        return response
    except Exception as exc:
        logger.error("LLM call failed: %s", exc)
        raise

