"""Search the web for a relevant source document using Exa."""

import json

import anthropic
from exa_py import Exa


def search_for_source(institution: str, query: str, anthropic_key: str, exa_key: str) -> dict:
    """Search for the best source document for institution + query using Exa.

    Returns a dict with keys: url, title
    """
    exa = Exa(api_key=exa_key)
    search_query = f"{institution} {query}"

    response = exa.search(search_query, num_results=10, type="auto")
    results = response.results

    if not results:
        raise ValueError(
            f"No search results found for '{institution} {query}'. "
            "Try a different institution name or rephrase your query."
        )

    # Use Claude Haiku (fast + cheap) to pick the most relevant result
    client = anthropic.Anthropic(api_key=anthropic_key)

    results_text = "\n".join(
        f"{i + 1}. Title: {r.title or '(no title)'}\n"
        f"   URL: {r.url}"
        for i, r in enumerate(results)
    )

    response_msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[
            {
                "role": "user",
                "content": (
                    f"I'm looking for data about '{query}' from '{institution}'.\n\n"
                    f"Search results:\n{results_text}\n\n"
                    "Which result is most likely to be an official source document "
                    "(annual report, sustainability report, regulatory filing, or data page) "
                    "that contains this data?\n"
                    'Reply with JSON only: {"index": <1-based>, "url": "<url>", "title": "<title>"}'
                ),
            }
        ],
    )

    raw = response_msg.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    picked = json.loads(raw.strip())
    return {"url": picked["url"], "title": picked["title"]}
