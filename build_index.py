"""
Builds (or rebuilds) the local semantic search index over your whole Joplin
archive. Run this once before using semantic_search for the first time, and
again any time you want the index to catch up with new or edited notes — it
is NOT automatic, since re-embedding everything on every agent run would be
far too slow.

Usage (with the venv active and JOPLIN_TOKEN set, same as agent.py):
    python build_index.py
"""

from joplin_tools import list_all_notes
from semantic_search import build_index


def main():
    print("Fetching every note from Joplin (this can take a moment for a big archive)...")
    notes = list_all_notes()
    print(f"Got {len(notes)} notes.")

    print(
        "Embedding locally — first run also downloads the embedding model "
        "(~80MB, one-time)..."
    )
    count = build_index(notes)

    print(f"Done. Indexed {count} notes. semantic_search is ready to use in agent.py.")


if __name__ == "__main__":
    main()
