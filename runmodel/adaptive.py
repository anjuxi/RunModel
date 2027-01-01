"""Adaptive serving: prompt/context pre-flight for the HTTP API.

RunModel serves ClenWT, whose prompts range from a few hundred tokens to
20k+ tokens. This module estimates the token length of an incoming prompt
without a tokenizer, so the API can reject requests that cannot fit the
window selected by the startup ladder with a clear 400 instead of silently
restarting the backend or switching models.
"""

from __future__ import annotations

# A generous safety margin on top of the raw estimate: prompts are tokenized
# by llama-server with the model's real tokenizer, which can differ from the
# character heuristic by ~20%. 1.3 keeps the pre-flight conservative.
_TOKEN_MARGIN = 1.3


def estimate_tokens(messages: list[dict] | list, *, margin: float = _TOKEN_MARGIN) -> int:
    """Estimate the prompt's token count without a model tokenizer.

    Heuristic weights (calibrated conservatively high):
      * CJK characters ~1 token each,
      * other (latin/digits/punctuation) ~0.35 token per char,
      * every message adds a small role/formatting overhead.

    The result is multiplied by ``margin`` so the pre-flight decision errs on
    the side of rejecting rather than letting llama-server reject the prompt.
    """
    total = 0.0
    for message in messages or []:
        if isinstance(message, dict):
            content = message.get("content", "")
        else:
            content = getattr(message, "content", "")
        if isinstance(content, str):
            for ch in content:
                total += 1.0 if ord(ch) > 0x2E80 else 0.35
        elif isinstance(content, list):
            # Multimodal content parts: count their text fields.
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += sum(1.0 if ord(c) > 0x2E80 else 0.35 for c in part["text"])
        total += 4  # role / separators
    return max(0, int(total * margin))
