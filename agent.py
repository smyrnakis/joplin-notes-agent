"""
A minimal, framework-free ReAct agent over your Joplin notes archive.

No LangGraph, no CrewAI — this is the loop those frameworks wrap, written by
hand so the mechanics stay visible: reason -> act (tool call) -> observe ->
repeat, capped at MAX_ITERATIONS, until the model decides it's done.
"""

import json
import os
import re
import sys

from dotenv import load_dotenv

load_dotenv()  # pull ANTHROPIC_API_KEY etc. from .env before clients are built

from anthropic import Anthropic
from colorama import init as colorama_init, Fore, Style

from help_text import get_help, help_screen, status_screen
from joplin_tools import (
    get_note,
    list_all_notes,
    list_notebooks,
    list_recent_notes,
    search_notes,
)
from semantic_search import build_index, semantic_search
from service_status import explain, record_usage

colorama_init(autoreset=True)

MODEL = os.environ.get("AGENT_MODEL", "claude-haiku-4-5-20251001")
MAX_ITERATIONS = 12  # hard cap — never let the loop run unbounded

if not os.environ.get("ANTHROPIC_API_KEY"):
    raise SystemExit(
        "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it "
        "in — see README.md. (Without it the SDK fails with a less obvious "
        "error deeper in the stack.)"
    )

client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment


def render_markdown_ansi(text: str) -> str:
    """
    Light-touch Markdown -> ANSI rendering, just for the terminal. Windows
    Terminal doesn't interpret **bold** or `code` as anything but literal
    asterisks/backticks, so this swaps the handful of constructs the system
    prompt asks the model to stick to into actual colour/style.
    """
    text = re.sub(r"\*\*(.+?)\*\*", f"{Style.BRIGHT}\\1{Style.NORMAL}", text)
    text = re.sub(r"`([^`]+)`", f"{Fore.CYAN}\\1{Fore.RESET}", text)
    lines = [
        f"{Style.DIM}{line}{Style.NORMAL}" if line.startswith("> ") else line
        for line in text.split("\n")
    ]
    return "\n".join(lines)

SYSTEM_PROMPT = """\
You are a research assistant over a personal Joplin notes archive spanning \
more than 9 years of notes, organized into notebooks by topic.

Rules:
- If the question clearly points to one area of life or work and you're not \
sure of the exact notebook name, call list_notebooks once and scope \
search_notes to a matching notebook if one is an obvious fit. Don't call \
list_notebooks for every question — only when it would meaningfully narrow \
the search.
- Always call search_notes before answering from memory. Never guess at \
note content you have not actually retrieved.
- For questions about recent activity ("what have I written lately", \
"anything from the last week") use list_recent_notes instead of guessing \
a keyword for search_notes.
- search_notes returns a short preview of each match, not the full text. \
Use these previews to judge relevance before deciding what to read in full.
- Only call get_note on the 1-2 notes whose preview actually looks like the \
answer. Don't fetch every match.
- If search_notes returns nothing useful, try again once with different \
keywords or without the notebook filter before giving up. If the question \
is more about a feeling, theme, or concept than specific words (e.g. "that \
time I was annoyed about onboarding"), use semantic_search instead — it \
finds notes that mean the same thing even with completely different wording.
- When you do answer, mention which note title(s) the information came from.
- Be concise. This is a personal notes lookup tool, not an essay generator.
- If the question is about YOU rather than about the notes — what you can \
do, how you search, how to rebuild the index, why you couldn't find \
something, what a setting does — call get_help and answer from what it \
returns. Never call search_notes for these; the answer is not in the \
user's notes, and never invent a command or setting that get_help didn't \
mention. Reply in your own words rather than pasting the whole screen \
back, and point at the exact command that helps (e.g. `reindex`, \
`status`, `help index`).
- If a tool result contains an "error" field, don't repeat the exact same \
call again — the id or query was wrong, not transient. Try a different id, \
a different search, or tell the user plainly that you couldn't find it.
- Format answers in light Markdown only: **bold** for emphasis, `code` for \
exact terms/paths, and "> " for quoting a note excerpt. Nothing fancier — \
this is rendered in a terminal, not a browser.
"""

TOOLS = [
    {
        "name": "list_notebooks",
        "description": (
            "List every notebook (folder) in the archive by name. Call this "
            "only when the question clearly points to one area (e.g. a "
            "specific project or topic) and you want to check whether a "
            "matching notebook exists, so you can scope search_notes to it."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "search_notes",
        "description": (
            "Full-text search across the user's Joplin notes. Returns "
            "matching note ids, titles, and a short preview of each (not "
            "the full body) — use the previews to judge relevance before "
            "calling get_note. Always call this before answering."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search keywords, e.g. 'CERN network setup'",
                },
                "notebook": {
                    "type": "string",
                    "description": (
                        "Optional exact notebook name (from list_notebooks) "
                        "to scope the search to. Omit to search everywhere."
                    ),
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_recent_notes",
        "description": (
            "List notes updated within the last N days, most recent first. "
            "Use for recency-style questions instead of guessing a keyword "
            "for search_notes — e.g. 'what have I written lately'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "How many days back to look (default 7)",
                }
            },
        },
    },
    {
        "name": "semantic_search",
        "description": (
            "Meaning-based search over the archive using local embeddings — "
            "finds notes that mean the same thing as the query even if they "
            "use completely different words. Use this when search_notes "
            "comes up empty, or the question is about a theme/feeling/concept "
            "rather than specific terms. Requires the index to have been "
            "built once via build_index.py."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What you're looking for, in plain language",
                },
                "top_k": {
                    "type": "integer",
                    "description": "How many matches to return (default 5)",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_help",
        "description": (
            "Look up how this agent itself works: what it can do, how its "
            "three search modes differ, the state of the semantic index and "
            "how to rebuild it, current settings, and fixes for common "
            "failures. Call this for any question about the agent rather "
            "than about the contents of the notes — never search_notes for "
            "those. Returns the same reference text the user sees when they "
            "type `help`, so everything in it is accurate."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": (
                        "Which section to read: 'overview' (what the agent "
                        "does, example questions, commands), 'search' (how "
                        "keyword vs meaning vs recency search differ), "
                        "'index' (the semantic index and rebuilding it), "
                        "'config' (current settings and tuning knobs), "
                        "'trouble' (common failures and fixes), or 'status' "
                        "(live check: is Joplin reachable, is the index "
                        "stale). Defaults to 'overview'."
                    ),
                }
            },
        },
    },
    {
        "name": "get_note",
        "description": (
            "Fetch the full body and metadata of one specific note by its id. "
            "The id MUST come from search_notes, list_recent_notes, or "
            "semantic_search — never from list_notebooks, which returns "
            "folder ids, not note ids. Use this only on the 1-2 notes whose "
            "preview actually looks like the answer."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "note_id": {
                    "type": "string",
                    "description": "The note id returned by search_notes",
                }
            },
            "required": ["note_id"],
        },
    },
]


def run_tool(name: str, tool_input: dict):
    """
    The 'Act' step: dispatch a tool_use block to the real Joplin adapter.

    Any failure here — a 404 on a stale/wrong note id, Joplin not running,
    a dropped connection — becomes an {'error': ...} result fed back to the
    model, instead of an uncaught exception crashing the whole session.
    """
    try:
        if name == "list_notebooks":
            return list_notebooks()
        if name == "search_notes":
            return search_notes(tool_input["query"], notebook=tool_input.get("notebook"))
        if name == "list_recent_notes":
            return list_recent_notes(days=tool_input.get("days", 7))
        if name == "semantic_search":
            return semantic_search(tool_input["query"], top_k=tool_input.get("top_k", 5))
        if name == "get_help":
            return {
                "help_text": get_help(
                    tool_input.get("topic", "overview"), MODEL, MAX_ITERATIONS
                )
            }
        if name == "get_note":
            return get_note(tool_input["note_id"])
        return {"error": f"unknown tool '{name}'"}
    except Exception as e:
        return {"error": str(e)}


def ask_agent(user_question: str) -> str:
    """Runs the full reason -> act -> observe loop for one question."""
    messages = [{"role": "user", "content": user_question}]

    for step in range(1, MAX_ITERATIONS + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )
        except Exception as e:
            # An expired key, an empty credit balance or a dropped connection
            # shouldn't dump a traceback into a conversation — the three have
            # completely different fixes, and explain() says which is which.
            return f"I couldn't reach the model. {explain(e)}"

        # Token counts for the `status` screen. Anthropic exposes no credit
        # balance on the standard API, so tallying what this process spent is
        # the only honest cost figure available.
        record_usage(response.usage)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            # Reason step decided it's done -> final answer
            return "".join(
                block.text for block in response.content if block.type == "text"
            )

        # Act + Observe: run every tool call the model asked for this turn
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"{Style.DIM}  [step {step}] {block.name}({block.input}){Style.NORMAL}")
                result = run_tool(block.name, block.input)
                if isinstance(result, dict) and "error" in result:
                    print(f"{Fore.RED}  [step {step}] -> error: {result['error']}{Fore.RESET}")
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result, default=str),
                    }
                )
        messages.append({"role": "user", "content": tool_results})

    return "Hit the iteration limit before finishing — try a narrower question."


def run_reindex():
    """
    Rebuild the semantic index without leaving the REPL. This blocks for a
    few minutes on a large archive, so it confirms first — and it re-embeds
    everything, since the index format has no notion of an incremental
    update.
    """
    print(
        f"{Style.DIM}  Rebuilding re-embeds every note locally and can take "
        f"a few minutes.{Style.NORMAL}"
    )
    if input(f"{Fore.GREEN}  proceed? [y/N] {Fore.RESET}").strip().lower() not in {
        "y",
        "yes",
    }:
        print("  Cancelled.\n")
        return

    try:
        print("  Fetching every note from Joplin...")
        notes = list_all_notes()
        print(f"  Got {len(notes):,} notes. Embedding...")
        count = build_index(notes)
        print(f"  Done. Indexed {count:,} notes.\n")
    except Exception as e:
        print(f"{Fore.RED}  Reindex failed: {e}{Fore.RESET}")
        print(f"{Style.DIM}  See `help trouble`.{Style.NORMAL}\n")


def handle_command(question: str) -> bool:
    """
    Intercept the REPL's own commands before they reach the model. Doing
    this locally keeps them instant and free, and means the agent can never
    invent a command that doesn't exist. Returns True if handled.
    """
    command, _, argument = question.lower().partition(" ")
    command = command.lstrip("/")

    if command in {"help", "?"}:
        print(render_markdown_ansi(help_screen(argument, MODEL, MAX_ITERATIONS)))
        return True
    if command == "status":
        print(render_markdown_ansi(status_screen(MODEL, MAX_ITERATIONS)))
        return True
    if command == "reindex":
        run_reindex()
        return True
    return False


def main():
    # Windows defaults stdout to cp1252 when it isn't a terminal, so piping
    # or redirecting output used to die on the emoji below with a
    # UnicodeEncodeError before a single answer was printed. Ask for UTF-8
    # and degrade to '?' rather than crashing on anything it still can't map.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("Hi! I'm your very own Joplin notes agent 😁 \nAsk about anything in your archive, 'help' to see what I can do, or 'quit' to exit.\n")
    while True:
        try:
            question = input(f"{Fore.GREEN}you> {Fore.RESET}").strip()
        except EOFError:
            # Piped input ran out (`echo "..." | python agent.py`). That's a
            # normal end of session, not a failure worth a traceback.
            break
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        if handle_command(question):
            continue
        answer = ask_agent(question)
        print(f"\n{Fore.MAGENTA}agent>{Fore.RESET} {render_markdown_ansi(answer)}\n")


if __name__ == "__main__":
    main()
