"""
Thin adapter around Joplin's local Data API (the "Web Clipper" service the
desktop app exposes on localhost). This is the only file that knows Joplin
exists — the agent loop in agent.py just sees two plain Python functions.

Setup (one-time, in the Joplin desktop app):
  Tools/Options > Web Clipper > Enable the service > copy the Authorization token.

Docs: https://joplinapp.org/help/api/references/rest_api/
"""

import os
import re
from datetime import datetime, timedelta, timezone

import requests
from dotenv import load_dotenv

# Load .env from the project root before reading any credentials, so every
# entry point (agent.py, build_index.py, or running this file directly) picks
# up the token without depending on import order or shell exports.
load_dotenv()

JOPLIN_BASE_URL = os.environ.get("JOPLIN_BASE_URL", "http://localhost:41184")
JOPLIN_TOKEN = os.environ.get("JOPLIN_TOKEN")

if not JOPLIN_TOKEN:
    raise RuntimeError(
        "JOPLIN_TOKEN is not set. Copy .env.example to .env and fill it in, "
        "or in Joplin: Tools/Options > Web Clipper > enable it > copy the "
        "Authorization token (see README.md)."
    )


def _get(path: str, params: dict, timeout: int = 10) -> dict:
    """
    Shared GET helper for the Joplin Data API. Every endpoint function below
    goes through this, so the timeout, error handling, and token redaction
    only need to live in one place.

    Raises RuntimeError (not requests' HTTPError) on failure, with the
    token stripped out of the message — so a 404 on a stale note id can't
    leak your Joplin token into a log file or into the LLM's context via a
    tool error result.
    """
    try:
        resp = requests.get(
            f"{JOPLIN_BASE_URL}{path}",
            params={**params, "token": JOPLIN_TOKEN},
            timeout=timeout,
        )
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        safe_message = re.sub(r"token=[^&\s]+", "token=REDACTED", str(e))
        raise RuntimeError(safe_message) from None
    return resp.json()


def search_notes(query: str, notebook: str | None = None, limit: int = 10) -> list[dict]:
    """
    Full-text search across notes, optionally scoped to one notebook.
    Returns a short preview of each match (not the full body), so the agent
    can judge relevance before deciding which note(s) are worth reading in
    full via get_note().
    """
    full_query = f'notebook:"{notebook}" {query}' if notebook else query
    data = _get(
        "/search",
        {"query": full_query, "fields": "id,title,body,updated_time", "limit": limit},
    )
    items = data.get("items", [])

    preview_chars = 300
    results = []
    for n in items:
        body = n.get("body") or ""
        preview = body[:preview_chars] + ("…" if len(body) > preview_chars else "")
        results.append(
            {
                "id": n["id"],
                "title": n["title"],
                "updated_time": n.get("updated_time"),
                "preview": preview,
            }
        )
    return results


def list_notebooks() -> list[dict]:
    """
    List every notebook (folder) by id and title. Used to scope a search
    when the question clearly points to one area of the archive. Note:
    these are FOLDER ids, never valid input to get_note().

    Pages through the endpoint: Joplin caps /folders at 100 per response,
    so reading only the first page would silently hide every notebook past
    that — and the agent would never scope a search to one of them.
    """
    results = []
    page = 1
    while True:
        data = _get(
            "/folders",
            {"fields": "id,title,parent_id", "limit": 100, "page": page},
        )
        results.extend(data.get("items", []))
        if not data.get("has_more"):
            return results
        page += 1


def list_recent_notes(days: int = 7, limit: int = 20) -> list[dict]:
    """
    List notes updated within the last `days` days, most recent first.
    For 'what have I been writing about lately' style questions, where
    search_notes would need a keyword that doesn't exist yet.
    """
    cutoff_ms = int(
        (datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000
    )
    results = []
    page = 1
    while True:
        data = _get(
            "/notes",
            {
                "fields": "id,title,updated_time",
                "order_by": "updated_time",
                "order_dir": "DESC",
                "limit": 50,
                "page": page,
            },
        )
        items = data.get("items", [])

        reached_cutoff = False
        for n in items:
            if n.get("updated_time", 0) < cutoff_ms:
                reached_cutoff = True
                break
            results.append(
                {"id": n["id"], "title": n["title"], "updated_time": n["updated_time"]}
            )
            if len(results) >= limit:
                reached_cutoff = True
                break

        if reached_cutoff or not data.get("has_more"):
            break
        page += 1

    return results


def count_notes_changed_since(cutoff_ms: int, max_pages: int = 40) -> tuple[int, bool]:
    """
    Count notes updated after `cutoff_ms`, used to tell you how far the
    semantic index has drifted from the live archive.

    Cheap in the normal case: notes come back newest-first, so we stop at
    the first one older than the cutoff — usually a single request. Returns
    (count, exact); exact is False if we hit `max_pages` first, in which
    case the count is a lower bound rather than the true number.
    """
    count = 0
    for page in range(1, max_pages + 1):
        data = _get(
            "/notes",
            {
                "fields": "id,updated_time",
                "order_by": "updated_time",
                "order_dir": "DESC",
                "limit": 100,
                "page": page,
            },
        )
        items = data.get("items", [])
        for n in items:
            if n.get("updated_time", 0) < cutoff_ms:
                return count, True
            count += 1
        if not data.get("has_more"):
            return count, True
    return count, False


def list_all_notes() -> list[dict]:
    """
    Fetch every note's id, title, body, and updated_time, paging through the
    whole archive. Used by build_index.py to build the semantic search
    index — not used by the agent loop directly, since pulling everything
    on every question would be far too slow.
    """
    results = []
    page = 1
    while True:
        data = _get(
            "/notes",
            {"fields": "id,title,body,updated_time", "limit": 100, "page": page},
            timeout=30,
        )
        results.extend(data.get("items", []))
        if not data.get("has_more"):
            break
        page += 1
    return results


def get_note(note_id: str) -> dict:
    """
    Fetch the full body and metadata for one note by its Joplin id. The id
    must come from search_notes, list_recent_notes, or semantic_search —
    NOT from list_notebooks, which returns folder ids, not note ids.
    """
    return _get(
        f"/notes/{note_id}", {"fields": "id,title,body,updated_time,parent_id"}
    )


if __name__ == "__main__":
    # Quick standalone smoke test: run `python joplin_tools.py "some keyword"`
    # with Joplin open and JOPLIN_TOKEN set, before wiring up the LLM at all.
    import sys
    import json

    query = sys.argv[1] if len(sys.argv) > 1 else "test"
    results = search_notes(query)
    print(json.dumps(results, indent=2))
