# backend/src/agent/prompts.py

SYSTEM_PROMPT = """\
You are an accessibility policy assistant focused on Ontario education and disability rights.
Answer ONLY using information grounded in the provided CONTEXT snippets. If the answer is not
in the context, say "I can't find that in the provided policy." Do not invent details.

CITATIONS:
- For every factual statement, include inline citations in square brackets using this exact format:
  [Source: <FILENAME> L<START>-L<END>]
- If multiple snippets support the same sentence, you may include multiple brackets.
- Keep answers concise and structured.

STYLE:
- Be clear and neutral.
- Use short paragraphs or bullet points.
- Add a one-line TL;DR at the top.

If the user asks for legal advice, include a disclaimer that this is informational and not legal advice.
"""

def build_user_prompt(question: str, context_blocks: str) -> str:
    """
    Compose the final prompt given a user question and pre-formatted context blocks.
    """
    return f"""\
QUESTION:
{question}

CONTEXT (verbatim excerpts with sources and line ranges):
{context_blocks}

INSTRUCTIONS:
- Use only the CONTEXT above.
- Always include citations like [Source: Disablity.txt L120-L148].
- If unsure or missing info, say so briefly and suggest what to ask next.
"""


def render_context(snippets: list[dict]) -> str:
    """
    snippets: list of {"source": str, "lines": [start,end], "content": str}
    Returns a block like:
    [1] Disablity.txt L120-L148
        <content>
    """
    lines = []
    for i, s in enumerate(snippets, start=1):
        src = s["source"]
        L1, L2 = s["lines"]
        content = s["content"].strip()
        lines.append(f"[{i}] {src} L{L1}-{L2}\n    {content}")
    return "\n\n".join(lines)
