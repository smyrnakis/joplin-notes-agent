"""
Everything the agent knows about itself: the help screens, the live status
readout, and the shared text behind both.

Two consumers, one source of truth:
  - agent.py's REPL intercepts `help`, `status` and `reindex` and prints
    these strings directly — free, instant, and impossible to hallucinate a
    command that doesn't exist.
  - the `get_help` tool hands the same strings to the model, so a fuzzily
    phrased question ("how do you operate?", "why can't you find X?") gets
    answered from fact rather than from the model's imagination.

Text is written in the same light Markdown the system prompt mandates
(**bold**, `code`), so agent.render_markdown_ansi() can style it for the
terminal while the model still receives clean plain text. ANSI codes have
zero display width, so the aligned columns below survive rendering.
"""

import os
import textwrap
from datetime import datetime, timezone

import numpy as np

from joplin_tools import (
    JOPLIN_BASE_URL,
    count_notes_changed_since,
    list_notebooks,
)
from semantic_search import EMBEDDING_MODEL, INDEX_PATH
from service_status import deepgram_balance, session_usage_summary

TOPICS = ("search", "index", "config", "trouble")


# --- live state helpers ------------------------------------------------------


def _index_state() -> dict:
    """
    Read what we can about the semantic index without loading the vectors.
    np.load on an .npz is lazy, so pulling `ids` alone doesn't decompress
    the (much larger) embeddings array.
    """
    if not os.path.exists(INDEX_PATH):
        return {"exists": False}

    state = {
        "exists": True,
        "path": INDEX_PATH,
        "built": datetime.fromtimestamp(os.path.getmtime(INDEX_PATH)),
        "size_mb": os.path.getsize(INDEX_PATH) / (1024 * 1024),
    }
    try:
        with np.load(INDEX_PATH, allow_pickle=True) as data:
            state["count"] = int(data["ids"].shape[0])
    except Exception as e:  # a truncated or half-written index shouldn't crash help
        state["count"] = None
        state["error"] = str(e)
    return state


def _ago(when: datetime) -> str:
    days = (datetime.now() - when).days
    if days <= 0:
        return "today"
    if days == 1:
        return "yesterday"
    return f"{days} days ago"


def _drift(state: dict) -> tuple[int, bool] | None:
    """
    How many notes have changed since the index was built. Returns
    (count, exact) or None if Joplin can't be reached. Cheap in the common
    case: notes come back newest-first, so we stop at the first one older
    than the index — usually one request.
    """
    if not state.get("exists"):
        return None
    cutoff_ms = int(state["built"].astimezone(timezone.utc).timestamp() * 1000)
    try:
        return count_notes_changed_since(cutoff_ms)
    except Exception:
        return None


def _index_summary(state: dict) -> str:
    """One line describing the index, for the overview header."""
    if not state.get("exists"):
        return "no semantic index yet (`reindex` to build one)"
    if state.get("count") is None:
        return "semantic index unreadable (`reindex` to rebuild)"
    return f"{state['count']:,} notes indexed {_ago(state['built'])}"


# --- topic screens -----------------------------------------------------------


def _overview(model: str, max_iterations: int) -> str:
    state = _index_state()
    return f"""\
  **Joplin notes agent** · `{model}` · {_index_summary(state)}

  **WHAT I DO**
    Answer questions about your Joplin archive. I search first, read the
    1-2 most promising notes in full, then answer — and I always name the
    notes the answer came from.

  **ASK ME THINGS LIKE**
    what did I write about the PowerShell bracket issue?
    find my notes on the Croatia trip itinerary            (keyword)
    that time I was annoyed about onboarding friction      (meaning)
    what have I written in the last 10 days?               (recency)
    what's in my CERN notebook about contracts?            (scoped)

  **COMMANDS**
    `help [topic]`   this screen; topics: {", ".join(f"`{t}`" for t in TOPICS)}
    `status`         connection, index freshness, current settings
    `reindex`        rebuild the semantic index (asks before it starts)
    `quit`           exit

  Indexing stays on this machine; only your questions and the note text I
  retrieve to answer them are sent to the Anthropic API.
"""


def _search_topic(model: str, max_iterations: int) -> str:
    return """\
  **SEARCH — how I look things up**

    Three ways in. I pick based on how you phrase the question, so phrasing
    is the steering wheel.

    **Keyword** — `search_notes`
      Exact word matching, straight from Joplin. Fast, and always current:
      a note you wrote ten seconds ago is findable immediately.
      Ask like: "what did I write about JSONPath conventions?"

    **Meaning** — `semantic_search`
      Compares what your question *means* against every indexed note, so it
      can match a note that never uses your words. Needs the index, and
      only knows the archive as of the last rebuild — see `help index`.
      Ask like: "that time I was annoyed about onboarding friction"

    **Recency** — `list_recent_notes`
      No keyword at all, just what changed lately.
      Ask like: "what have I written in the last 10 days?"

    **Scoping** — I can narrow a search to a single notebook when the
    question clearly points at one area. Naming it helps: "in my CERN
    notebook, ...".

    Whichever I use, I read short previews of the matches first and open
    only the ones that look right — so I answer from real note text rather
    than guessing from titles.
"""


def _index_topic(model: str, max_iterations: int) -> str:
    state = _index_state()

    if not state.get("exists"):
        current = f"      No index on this machine yet (looked for {INDEX_PATH}).\n"
    elif state.get("count") is None:
        current = f"      {INDEX_PATH} exists but couldn't be read — rebuild it.\n"
    else:
        current = (
            f"      {state['count']:,} notes · built "
            f"{state['built']:%Y-%m-%d} ({_ago(state['built'])}) · "
            f"{state['size_mb']:.1f} MB\n"
        )
        drift = _drift(state)
        if drift and drift[0]:
            count, exact = drift
            qualifier = "" if exact else "at least "
            current += (
                f"      {qualifier}{count:,} notes changed since — "
                "rebuild to catch up\n"
            )

    return f"""\
  **SEMANTIC INDEX**

    **What it is**
      One local file, `{INDEX_PATH}`, holding a 384-number vector per
      note. It's what lets me search by meaning instead of by exact words.

    **Current state**
{current}
    **Rebuilding**
      From here      reindex        (asks first, then blocks for minutes)
      From a shell   python build_index.py

      A rebuild is a full re-embed of the whole archive, not incremental.

    **When to rebuild**
      After adding or editing a batch of notes. Worth knowing: keyword
      search sees new notes *immediately* — only meaning-based search is
      limited to what existed at the last rebuild. If I miss a note you're
      sure exists, that's usually why, and rephrasing with exact words from
      it will find it.

    **What leaves your machine**
      Nothing, for this part. The embedding model runs locally and the
      index file is git-ignored.
"""


def _config_topic(model: str, max_iterations: int) -> str:
    return f"""\
  **CONFIGURATION**

    Set these in `.env` (copy `.env.example` if you haven't). Current
    values, whether from `.env` or the built-in defaults:

      AGENT_MODEL           {model}
      JOPLIN_BASE_URL       {JOPLIN_BASE_URL}
      EMBEDDING_MODEL       {EMBEDDING_MODEL}
      SEMANTIC_INDEX_PATH   {INDEX_PATH}

    In code, in `agent.py`:
      MAX_ITERATIONS        {max_iterations} — hard cap on tool calls for one
                            question. Raise it for questions that need to
                            synthesise across several notes.
      SYSTEM_PROMPT         my rules — tighten this first if I over- or
                            under-search.
      TOOLS[*].description  all I know about each tool. Vague wording here
                            is what makes me pick the wrong one.

    Changing `EMBEDDING_MODEL` invalidates the existing index — run
    `reindex` after, or meaning-based search will compare vectors from two
    different models and return nonsense.
"""


def _trouble_topic(model: str, max_iterations: int) -> str:
    return f"""\
  **WHEN THINGS BREAK**

    **Every search errors, or "connection refused"**
      Joplin desktop isn't running, or the Web Clipper service is off.
      Joplin > Tools/Options > Web Clipper > Enable. Run `status` to
      confirm I can reach it.

    **"No semantic index found yet"**
      You haven't built one on this machine. Run `reindex`. Keyword search
      works fine in the meantime.

    **I can't find a note you're sure exists**
      Most likely it's newer than the index. Rephrase using exact words
      from the note — that routes to keyword search, which is always
      current. `status` will tell you if the index has drifted.

    **"Hit the iteration limit"**
      The question needed more than {max_iterations} tool calls. Split it into
      two narrower questions, or raise `MAX_ITERATIONS` (see `help config`).

    **Nothing runs at all after a reboot**
      The venv isn't active — your prompt should start with `(.venv)`. The
      `joplin` launcher handles that for you from any directory.
"""


_TOPIC_RENDERERS = {
    "": _overview,
    "search": _search_topic,
    "index": _index_topic,
    "config": _config_topic,
    "trouble": _trouble_topic,
}


# --- public entry points -----------------------------------------------------


def help_screen(topic: str, model: str, max_iterations: int) -> str:
    """The `help` / `help <topic>` screen. Unknown topics list the real ones."""
    renderer = _TOPIC_RENDERERS.get(topic.strip().lower())
    if renderer is None:
        known = ", ".join(f"`{t}`" for t in TOPICS)
        return f"  No help topic `{topic}`. Try `help` on its own, or: {known}\n"
    return renderer(model, max_iterations)


def status_screen(model: str, max_iterations: int) -> str:
    """
    Live diagnostics. Note that no key or token material is printed, only
    whether each is set — this text can also reach the model via get_help,
    and joplin_tools already goes out of its way to keep tokens out of
    anything the LLM sees.
    """
    lines = [
        "  **STATUS**",
        "",
        f"    Model            {model}",
        f"    Max loop steps   {max_iterations}",
        "",
    ]

    try:
        notebooks = list_notebooks()
        lines.append(f"    Joplin           {JOPLIN_BASE_URL}  reachable")
        lines.append(f"    Notebooks        {len(notebooks):,}")
    except Exception as e:
        lines.append(f"    Joplin           {JOPLIN_BASE_URL}  UNREACHABLE")
        lines.append(f"                     {e}")
        lines.append("                     Is Joplin desktop open with Web")
        lines.append("                     Clipper enabled? See `help trouble`.")
    lines.append("")

    state = _index_state()
    if not state.get("exists"):
        lines.append(f"    Semantic index   {INDEX_PATH}  NOT BUILT")
        lines.append("                     `reindex` to build it; keyword")
        lines.append("                     search works without it")
    elif state.get("count") is None:
        lines.append(f"    Semantic index   {INDEX_PATH}  UNREADABLE")
        lines.append(f"                     {state.get('error', '')}")
    else:
        lines.append(f"    Semantic index   {INDEX_PATH}  found")
        lines.append(
            f"                     {state['count']:,} notes · built "
            f"{state['built']:%Y-%m-%d} ({_ago(state['built'])}) · "
            f"{state['size_mb']:.1f} MB"
        )
        drift = _drift(state)
        if drift is None:
            lines.append("                     (couldn't check for drift —")
            lines.append("                      Joplin unreachable)")
        elif drift[0]:
            count, exact = drift
            qualifier = "" if exact else "at least "
            lines.append(
                f"                     {qualifier}{count:,} notes changed "
                "since — run `reindex`"
            )
        else:
            lines.append("                     up to date")
    lines.append(f"    Embedding model  {EMBEDDING_MODEL}")
    lines.append("")

    # Paid services. The two providers genuinely differ in what they will
    # tell you, and the labels say so rather than implying both are balances:
    # Deepgram publishes remaining credit, Anthropic publishes nothing on the
    # standard API, so its figure is this process's own metered spend.
    lines.append(f"    Anthropic spend  {session_usage_summary(model)}")
    lines.append("                     this session only — Anthropic exposes")
    lines.append("                     no balance on the standard API")
    for wrapped in textwrap.wrap(
        f"Deepgram credit  {deepgram_balance()}",
        width=56,
        initial_indent="    ",
        subsequent_indent="                     ",
    ):
        lines.append(wrapped)
    lines.append("")

    for var in ("ANTHROPIC_API_KEY", "JOPLIN_TOKEN", "DEEPGRAM_API_KEY"):
        lines.append(f"    {var:<18} {'set' if os.environ.get(var) else 'MISSING'}")
    # Optional: only used by `status` to read the balance above, so its
    # absence is a missing feature rather than a broken configuration.
    admin = "set" if os.environ.get("DEEPGRAM_ADMIN_KEY") else "not set (optional)"
    lines.append(f"    {'DEEPGRAM_ADMIN_KEY':<18} {admin}")

    return "\n".join(lines) + "\n"


def get_help(topic: str, model: str, max_iterations: int) -> str:
    """
    The `get_help` tool's backing function. Same strings the REPL prints, so
    there's exactly one place to edit when behaviour changes.
    """
    normalised = (topic or "").strip().lower()
    if normalised in {"status", "state", "diagnostics"}:
        return status_screen(model, max_iterations)
    if normalised in {"overview", "all", "general"}:
        normalised = ""
    return help_screen(normalised, model, max_iterations)
