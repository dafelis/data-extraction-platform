"""Search the web for a relevant source document using Exa."""

import json

import anthropic
from exa_py import Exa


def search_for_source(
    institution: str,
    query: str,
    anthropic_key: str,
    exa_key: str,
    clarification: str = "",
) -> dict:
    """Search for source documents for institution + query using Exa.

    Returns:
        {url, title, candidates: [{url, title}, ...]}
        where candidates is a ranked list of all plausible sources.
    """
    exa = Exa(api_key=exa_key)
    search_query = f"{institution} {query} annual report sustainability report"
    if clarification:
        search_query = f"{search_query} {clarification}"

    response = exa.search(search_query, num_results=10, type="auto")
    results = response.results

    if not results:
        raise ValueError(
            f"No search results found for '{institution} {query}'. "
            "Try a different institution name or rephrase your query."
        )

    # Sort so PDF URLs appear first — they tend to be better structured sources
    pdf_results = [r for r in results if r.url.lower().split("?")[0].endswith(".pdf")]
    other_results = [r for r in results if not r.url.lower().split("?")[0].endswith(".pdf")]
    sorted_results = pdf_results + other_results

    # Use Claude Haiku to rank all results, preferring official documents
    client = anthropic.Anthropic(api_key=anthropic_key)

    results_text = "\n".join(
        f"{i + 1}. Title: {r.title or '(no title)'}\n"
        f"   URL: {r.url}"
        for i, r in enumerate(sorted_results)
    )

    clarification_note = (
        f"\nImportant clarification from the user: '{clarification}'"
        if clarification else ""
    )

    response_msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": (
                    f"I'm looking for data about '{query}' from '{institution}'.{clarification_note}\n\n"
                    f"Search results:\n{results_text}\n\n"
                    "Rank these from most to least likely to contain the requested data. "
                    "Strongly prefer PDF reports, sustainability reports, annual reports, "
                    "and regulatory filings over general web pages or news articles. "
                    "Prefer reports from the parent/group company rather than subsidiaries "
                    "or regional divisions, unless the query specifically refers to a subsidiary. "
                    "Include only results with a reasonable chance of containing the data.\n"
                    'Reply with JSON only: {"ranked": [{"url": "<url>", "title": "<title>"}, ...]}'
                ),
            }
        ],
    )

    raw = response_msg.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    parsed = json.loads(raw.strip())
    ranked = parsed.get("ranked", [])

    if not ranked:
        raise ValueError(
            f"Could not identify a suitable source for '{institution} {query}'. "
            "Try rephrasing your query."
        )

    return {
        "url": ranked[0]["url"],
        "title": ranked[0]["title"],
        "candidates": ranked,
    }
