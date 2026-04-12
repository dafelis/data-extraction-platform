"""Search the web for a relevant source document using DuckDuckGo."""

import json

import anthropic
from duckduckgo_search import DDGS


def _ddg_search(query: str, max_results: int = 10) -> list:
    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


def search_for_source(institution: str, query: str, anthropic_key: str) -> dict:
    """Search DuckDuckGo for the best source document for institution + query.

    Returns a dict with keys: url, title
    """
    # Try progressively simpler queries until we get results
    candidates = [
        f"{institution} {query} annual report",
        f"{institution} {query} report",
        f"{institution} {query}",
    ]

    results = []
    for search_query in candidates:
        results = _ddg_search(search_query)
        if results:
            break

    if not results:
        raise ValueError(
            f"No search results found for '{institution} {query}'. "
            "Try a different institution name or check your internet connection."
        )

    # Use Claude Haiku (fast + cheap) to pick the most relevant result
    client = anthropic.Anthropic(api_key=anthropic_key)

    results_text = "\n".join(
        f"{i + 1}. Title: {r.get('title', '')}\n"
        f"   URL: {r.get('href', '')}\n"
        f"   Snippet: {r.get('body', '')}"
        for i, r in enumerate(results)
    )

    response = client.messages.create(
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

    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    picked = json.loads(raw.strip())
    return {"url": picked["url"], "title": picked["title"]}
