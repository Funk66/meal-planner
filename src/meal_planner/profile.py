from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from psycopg import connect
from psycopg.types.json import Json

DEFAULT_LLM_MODEL = "qwen2.5:7b"

PREFERENCE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "add": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string"},
                    "value": {"type": "string"},
                    "strength": {"type": "integer"},
                },
                "required": ["type", "value", "strength"],
                "additionalProperties": False,
            },
        },
        "deactivate": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["type", "value"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["add", "deactivate"],
    "additionalProperties": False,
}

FEEDBACK_PROMPT = """\
You are extracting user preferences and constraints from feedback.
Return ONLY JSON that matches the schema. If nothing is found, return:
{"add": [], "deactivate": []}

Valid preference types include:
- allergy
- avoid_ingredient
- dislike
- like
- dietary
- nutrition_goal
- prefer_ingredient
- cuisine
- equipment
- spicy_preference

Guidelines:
- Normalize ingredient names to singular, lowercase where possible (e.g., "peanuts" -> "peanut").
- Strength is 1 (weak) to 5 (strong). Allergies and strict avoids should be 5.
- If the user says they no longer want something, add it to "deactivate".
"""

CONFLICT_RULES = {
    ("allergy", "like"),
    ("allergy", "prefer_ingredient"),
    ("allergy", "spicy_preference"),
    ("avoid_ingredient", "like"),
    ("avoid_ingredient", "prefer_ingredient"),
    ("dislike", "like"),
    ("dislike", "prefer_ingredient"),
}


@dataclass
class Settings:
    postgres_connection_string: str
    ollama_base_url: str
    llm_model: str


def load_settings() -> Settings:
    load_dotenv()
    connection = os.getenv("POSTGRES_CONNECTION_STRING")
    if not connection:
        raise RuntimeError("POSTGRES_CONNECTION_STRING is not set in the environment")
    return Settings(
        postgres_connection_string=connection,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        llm_model=os.getenv("OLLAMA_LLM_MODEL", DEFAULT_LLM_MODEL),
    )


def ensure_profile_schema(conn) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id BIGSERIAL PRIMARY KEY,
            handle TEXT UNIQUE NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_preferences (
            id BIGSERIAL PRIMARY KEY,
            user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            type TEXT NOT NULL,
            value TEXT NOT NULL,
            strength SMALLINT NOT NULL DEFAULT 3,
            source TEXT NOT NULL DEFAULT 'explicit_feedback',
            active BOOLEAN NOT NULL DEFAULT true,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_user_preferences_user_active
        ON user_preferences(user_id, active)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_feedback (
            id BIGSERIAL PRIMARY KEY,
            user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            text TEXT NOT NULL,
            context_recipe_id BIGINT NULL,
            parsed_json JSONB NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )


def ensure_user(conn, handle: str) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE handle = %s", (handle,))
        row = cur.fetchone()
        if row:
            return int(row[0])
        cur.execute(
            "INSERT INTO users (handle) VALUES (%s) RETURNING id",
            (handle,),
        )
        return int(cur.fetchone()[0])


def normalize_value(value: str) -> str:
    return value.strip().lower()


def extract_preferences(llm: ChatOllama, text: str) -> dict[str, Any]:
    response = llm.invoke(f"{FEEDBACK_PROMPT}\n\nUser feedback:\n{text}")

    # LangChain message content can be either a plain string or a structured content list.
    # Pyright flags json.loads(...) because content is not guaranteed to be a string.
    raw_content: Any = getattr(response, "content", response)
    if isinstance(raw_content, str):
        content = raw_content
    else:
        # Fallback: serialize structured content into a string that we can attempt to parse.
        content = json.dumps(raw_content, ensure_ascii=False)

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse preference JSON: {content}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("Preference extraction returned non-object JSON")
    parsed.setdefault("add", [])
    parsed.setdefault("deactivate", [])
    return parsed


def fetch_active_preferences(conn, user_id: int) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, type, value, strength, source
            FROM user_preferences
            WHERE user_id = %s AND active = true
            """,
            (user_id,),
        )
        rows = cur.fetchall()
    return [
        {
            "id": row[0],
            "type": row[1],
            "value": row[2],
            "strength": row[3],
            "source": row[4],
        }
        for row in rows
    ]


def _conflicts(new_type: str, old_type: str) -> bool:
    return (new_type, old_type) in CONFLICT_RULES or (old_type, new_type) in CONFLICT_RULES


def apply_preferences(
    conn,
    user_id: int,
    updates: dict[str, Any],
    source: str = "explicit_feedback",
) -> dict[str, list[dict[str, Any]]]:
    existing = fetch_active_preferences(conn, user_id)
    existing_by_key = {
        (pref["type"], pref["value"]): pref for pref in existing
    }

    conflicts: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []
    deactivated: list[dict[str, Any]] = []

    with conn.cursor() as cur:
        for item in updates.get("deactivate", []):
            pref_type = normalize_value(str(item.get("type", "")))
            value = normalize_value(str(item.get("value", "")))
            if not pref_type or not value:
                continue
            cur.execute(
                """
                UPDATE user_preferences
                SET active = false, updated_at = now()
                WHERE user_id = %s AND type = %s AND value = %s AND active = true
                """,
                (user_id, pref_type, value),
            )
            if cur.rowcount:
                deactivated.append({"type": pref_type, "value": value})

        for item in updates.get("add", []):
            pref_type = normalize_value(str(item.get("type", "")))
            value = normalize_value(str(item.get("value", "")))
            strength = int(item.get("strength", 3))
            if not pref_type or not value:
                continue
            if (pref_type, value) in existing_by_key:
                cur.execute(
                    """
                    UPDATE user_preferences
                    SET strength = %s, updated_at = now(), active = true
                    WHERE id = %s
                    """,
                    (strength, existing_by_key[(pref_type, value)]["id"]),
                )
                added.append({"type": pref_type, "value": value, "strength": strength})
                continue

            for existing_pref in existing:
                if existing_pref["value"] != value:
                    continue
                if _conflicts(pref_type, existing_pref["type"]):
                    cur.execute(
                        """
                        UPDATE user_preferences
                        SET active = false, updated_at = now()
                        WHERE id = %s
                        """,
                        (existing_pref["id"],),
                    )
                    conflicts.append(
                        {
                            "new": {"type": pref_type, "value": value},
                            "old": {
                                "type": existing_pref["type"],
                                "value": existing_pref["value"],
                            },
                        }
                    )

            cur.execute(
                """
                INSERT INTO user_preferences (user_id, type, value, strength, source)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (user_id, pref_type, value, strength, source),
            )
            added.append({"type": pref_type, "value": value, "strength": strength})

    return {"added": added, "deactivated": deactivated, "conflicts": conflicts}


def record_feedback(conn, user_id: int, text: str, parsed: dict[str, Any]) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO user_feedback (user_id, text, parsed_json)
            VALUES (%s, %s, %s)
            """,
            (user_id, text, Json(parsed)),
        )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Manage user preference profiles")
    parser.add_argument("--user", default="default")
    parser.add_argument("--init-db", action="store_true")
    parser.add_argument("--text", help="Feedback text to parse and store")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    settings = load_settings()

    llm = ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        format=PREFERENCE_JSON_SCHEMA,
    )

    with connect(settings.postgres_connection_string) as conn:
        ensure_profile_schema(conn)
        user_id = ensure_user(conn, args.user)
        conn.commit()

        if args.init_db and not args.text and not args.show:
            print(f"Initialized profile tables. user_id={user_id}")
            return

        if args.text:
            parsed = extract_preferences(llm, args.text)
            summary = apply_preferences(conn, user_id, parsed)
            record_feedback(conn, user_id, args.text, parsed)
            conn.commit()
            print(json.dumps(summary, indent=2))
            return

        if args.show:
            prefs = fetch_active_preferences(conn, user_id)
            print(json.dumps(prefs, indent=2))
            return


if __name__ == "__main__":
    main()
