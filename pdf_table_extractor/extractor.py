"""Use Claude to find the right table and extract structured JSON from it."""

import json

import anthropic


def find_matching_table(
    tables: list[str],
    query: str,
    client: anthropic.Anthropic,
) -> tuple[int | None, str]:
    """Ask Claude which table best matches the user's natural-language query.

    Returns (table_index, reason). table_index is None if no table matches.
    """
    if not tables:
        return None, "No tables found in the document."

    tables_text = "\n\n".join(
        f"TABLE {i}:\n{table}" for i, table in enumerate(tables)
    )

    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=2048,
        system=(
            "You are an expert at identifying relevant tables in documents. "
            "Given a list of tables and a user query, identify which table (if any) "
            "best matches what the user is looking for. "
            "Return null for table_index when no table is a reasonable match."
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
                        "table_index": {
                            "anyOf": [{"type": "integer"}, {"type": "null"}]
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["table_index", "reason"],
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
    return data["table_index"], data["reason"]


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
