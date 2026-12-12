"""Optional answer generation with citations, using the Anthropic API.

Retrieval works without this. Set ANTHROPIC_API_KEY to turn it on.
"""
from __future__ import annotations

import os

SYSTEM = (
    "You answer questions about the MUTCD 11th Edition (with Revision 1) using only the excerpts given. "
    "Cite every claim with its section and paragraph, like [2B.11 P1]. "
    "Say whether each provision is a Standard (shall), Guidance (should), Option (may) or Support. "
    "If the excerpts do not answer the question, say so. Do not use outside knowledge."
)
MODEL = os.environ.get("MUTCD_QA_MODEL", "claude-sonnet-5-5")


def format_context(sections: list[dict]) -> str:
    parts = []
    for s in sections:
        for c in s["chunks"]:
            parts.append(f"[{c['section']} P{int(c['para'])}] Section {c['section']} {c['title']} "
                         f"({c['type']}, page {c['page']}): {c['text']}")
    return "\n\n".join(parts)


def generate_answer(question: str, sections: list[dict]) -> str | None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL,
        max_tokens=800,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Excerpts:\n\n{format_context(sections)}\n\nQuestion: {question}"}],
    )
    return msg.content[0].text
