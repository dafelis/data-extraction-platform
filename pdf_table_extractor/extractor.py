"""Use Claude to find the right table and extract structured JSON from it."""

import json

import anthropic


def find_matching_table(
    tables: list[str],
    query: str,
    client: anthropic.Anthropic,
) -> tuple[list[dict], str]:
    """Ask Claude to rank all tables by relevance to the user's query.

    Returns (ranked, reason) where ranked is a list of dicts ordered best to
    worst: [{index: int, score: int}, ...]. score is 0-100. Empty if no tables.
    """
    if not tables:
        return [], "No tables found in the document."

    # Use truncated previews for ranking — headers + a few rows is enough
    # to identify relevance without hitting token limits
    tables_text = "\n\n".join(
        f"TABLE {i}:\n{table[:600]}{'...' if len(table) > 600 else ''}"
        for i, table in enumerate(tables)
    )

    with client.messages.stream(
        model="claude-haiku-4-5-20251001",
        max_tokens=4096,
        system=(
            "You are an expert at identifying relevant tables in documents. "
            "Given a list of table previews and a user query, rank ALL tables from best to worst match "
            "and assign each a relevance score from 0 to 100 (100 = perfect match, 0 = completely unrelated). "
            "Every table must appear in the ranking. Return an empty array only if there are no tables at all. "
            "Keep the reason field to one sentence."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    f"User is looking for: {query}\n\n"
                    f"Table previews from the document:\n\n{tables_text}"
                ),
            }
        ],
        output_config={
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "ranked": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "index": {"type": "integer"},
                                    "score": {"type": "integer"},
                                },
                                "required": ["index", "score"],
                                "additionalProperties": False,
                            },
                            "description": "All tables ordered best to worst, each with a 0-100 relevance score.",
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["ranked", "reason"],
                    "additionalProperties": False,
                },
            }
        },
    ) as stream:
        final_message = stream.get_final_message()

    text = next((b.text for b in final_message.content if b.type == "text"), None)
    if text is None:
        raise ValueError("Claude returned no text response. Content blocks: "
                         + str([b.type for b in final_message.content]))
    data = json.loads(text)
    return data["ranked"], data["reason"]


def extract_from_text(
    text: str,
    query: str,
    client: anthropic.Anthropic,
) -> dict:
    """Extract relevant data from free-form page text using Claude.

    Used as a fallback when no HTML tables are found.
    """
    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=8192,
        system=(
            "You are an expert at finding and extracting structured information from "
            "web pages and documents. Given a body of text and a user query, find the "
            "relevant data and return it as clean, structured JSON. Use arrays of objects "
            "for tabular data. Return raw JSON only, with no markdown code fences or explanation."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    f"Request: {query}\n\n"
                    f"Document text:\n{text}\n\n"
                    "Extract the relevant information as structured JSON."
                ),
            }
        ],
    ) as stream:
        final_message = stream.get_final_message()

    text_out = next((b.text for b in final_message.content if b.type == "text"), None)
    if text_out is None:
        raise ValueError("Claude returned no text response.")
    text_out = text_out.strip()
    if text_out.startswith("```"):
        text_out = text_out.split("\n", 1)[1]
        text_out = text_out.rsplit("```", 1)[0]
    return json.loads(text_out.strip())


def extract_full_table(
    table: str,
    client: anthropic.Anthropic,
) -> dict:
    """Extract every column and row from the table as structured JSON, without filtering."""
    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=8192,
        system=(
            "You are an expert at extracting structured information from tables. "
            "Given a markdown table, extract ALL data from it as clean, structured JSON — "
            "every column and every row, nothing omitted. "
            "Use arrays of objects for row-based data. "
            "Return raw JSON only, with no markdown code fences or explanation."
        ),
        messages=[
            {
                "role": "user",
                "content": f"Extract all data from this table:\n\n{table}",
            }
        ],
    ) as stream:
        final_message = stream.get_final_message()

    text = next((b.text for b in final_message.content if b.type == "text"), None)
    if text is None:
        raise ValueError("Claude returned no text response.")
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        text = text.rsplit("```", 1)[0]
    return json.loads(text.strip())


def extract_from_table(
    table: str,
    query: str,
    client: anthropic.Anthropic,
) -> dict:
    """Ask Claude to extract information from the given table as structured JSON.

    The JSON schema is determined by Claude based on the table's content and
    the user's query — no fixed schema is imposed.
    """
    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=8192,
        system=(
            "You are an expert at extracting structured information from tables. "
            "Given a markdown table and a user query, extract only the relevant "
            "information as clean, structured JSON. Design the JSON schema to best "
            "represent the data — use arrays of objects for row-based data, "
            "or a flat object for single-value lookups. "
            "Return raw JSON only, with no markdown code fences or explanation."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    f"Request: {query}\n\n"
                    f"Table:\n{table}\n\n"
                    "Extract the relevant information as structured JSON."
                ),
            }
        ],
    ) as stream:
        final_message = stream.get_final_message()

    text = next((b.text for b in final_message.content if b.type == "text"), None)
    if text is None:
        raise ValueError("Claude returned no text response. Content blocks: "
                         + str([b.type for b in final_message.content]))
    # Strip markdown code fences if Claude wrapped the JSON
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        text = text.rsplit("```", 1)[0]
    return json.loads(text.strip())
