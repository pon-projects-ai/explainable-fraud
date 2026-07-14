"""
Turns the structured output of FraudExplainer.explain() into a short,
human-readable explanation for a fraud reviewer.
"""

import json
import os
from anthropic import Anthropic

SYSTEM_PROMPT = """You explain fraud-model decisions to a human reviewer.

You will receive: a fraud probability, a ranked list of named feature drivers
with their signed SHAP contribution (positive = pushes toward fraud, negative
= pushes toward legitimate), and a summary of additional anonymized signals.

Write 2-3 sentences explaining the decision. Rules:
- Only reference facts present in the input. Never invent values, thresholds,
  or reasons not supported by the drivers given.
- Reference specific numbers (the amount, the probability) where useful.
- If the anonymized signals' net contribution is large relative to the named
  drivers, say so plainly rather than ignoring it.
- Plain language, no jargon like "SHAP value" or "log-odds" — the reader is
  a fraud analyst, not a data scientist.
- State the probability once, near the start."""


def explain_in_plain_language(explanation: dict, client: Anthropic | None = None) -> str:
    """
    explanation: output of FraudExplainer.explain()
    client: optional pre-built Anthropic client (reuse across calls instead
        of creating one per request)
    """
    if client is None:
        client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    response = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=300,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": json.dumps(explanation, indent=2),
        }],
    )
    return response.content[0].text
