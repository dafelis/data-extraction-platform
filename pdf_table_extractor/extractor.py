"""Use Claude to find the right table and extract structured JSON from it."""

import json

import anthropic


def find_matching_table(
    tables: list[str],
    query: str,
    client: anthropic.Anthropic,
) -> tuple[list[int], str]:
    """Ask Claude to rank all tables by relevance to the user's query.

    Returns (ranked_indices, reason). ranked_indices is an ordered list of
    table indices from best to worst match; empty list if no table matches.
    """
    if not tables:
        return [], "No tables found in the document."

    tables_text = "\n\n".join(
        f"TABLE {i}:\n{table}" for i, table in enumerate(tables)
    )

    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=2048,
        system=(
            "You are an expert at identifying relevant tables in documents. "
            "Given a list of tables and a user query, rank all tables that could "
            "plausibly match the query from best to worst. Only include tables with "
            "at least some relevance. Return an empty array if no table is a reasonable match."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    f"User is looking for: {query}\n\n"
                    f"Tables found in the document:\n\n{tables_text}"
                ),
            }
        ],
        output_config={
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "ranked_indices": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Table indices ordered best to worst match. Empty if no match.",
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["ranked_indices", "reason"],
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
    return data["ranked_indices"], data["reason"]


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
