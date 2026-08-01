"""
Semantic search over your Joplin notes, using a small embedding model that
runs entirely on your own machine — no extra API key, and your note text
never leaves your laptop for this part (only the LLM call in agent.py does).

Two-phase design, deliberately:
  1. build_index.py (run manually, occasionally) embeds every note ONCE and
     saves the vectors to disk.
  2. semantic_search() here just embeds the user's query (one tiny vector)
     and compares it against the saved index — fast, no re-embedding of
     your whole archive on every question.

Why this exists alongside search_notes: keyword search finds notes that
contain your exact words. Semantic search finds notes that mean the same
thing even if you used completely different words at the time — e.g.
"that thing where I was annoyed about onboarding friction" might actually
be filed under a note titled "CS process notes" that never uses either
of those exact words.
"""

import os

import numpy as np

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
INDEX_PATH = os.environ.get("SEMANTIC_INDEX_PATH", "note_embeddings.npz")
PREVIEW_CHARS = 300
MAX_EMBED_CHARS = 4000  # cap per-note input so indexing stays fast

_model = None  # loaded lazily so importing this file doesn't load the model


def _get_model() -> "SentenceTransformer":  # noqa: F821 - imported lazily below
    global _model
    if _model is None:
        # Quiet the Hugging Face download/weight-loading progress bars before
        # the import reads them. They are harmless, but the deferred import
        # means they now appear mid-conversation — a progress bar unspooling
        # between a spoken question and its answer looks like a malfunction.
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

        # Imported here, not at module scope: `sentence_transformers` drags in
        # torch, which costs ~10s of process startup. Most questions never
        # reach semantic search, and the voice front-end pays that delay as
        # dead air before it can even listen. Deferring it means only the
        # first semantic_search() call waits.
        from sentence_transformers import SentenceTransformer

        # First call downloads the model (~80MB) and caches it locally.
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def build_index(notes: list[dict], path: str = INDEX_PATH) -> int:
    """
    Embeds title+body for every note in `notes` and saves vectors + the
    metadata needed to display results, to a single local file.
    Returns the number of notes indexed.
    """
    model = _get_model()

    ids, titles, updated_times, previews, texts = [], [], [], [], []
    for n in notes:
        body = n.get("body") or ""
        texts.append(f"{n['title']}\n\n{body}"[:MAX_EMBED_CHARS])
        ids.append(n["id"])
        titles.append(n["title"])
        updated_times.append(n.get("updated_time") or 0)
        previews.append(body[:PREVIEW_CHARS] + ("…" if len(body) > PREVIEW_CHARS else ""))

    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    np.savez(
        path,
        ids=np.array(ids),
        titles=np.array(titles),
        updated_times=np.array(updated_times),
        previews=np.array(previews),
        embeddings=embeddings,
    )
    return len(ids)


def semantic_search(query: str, top_k: int = 5, path: str = INDEX_PATH) -> list[dict]:
    """
    Embeds `query` and returns the top_k most similar notes from the saved
    index, each with a similarity score from 0 (unrelated) to 1 (near-exact).
    """
    if not os.path.exists(path):
        return [
            {
                "error": (
                    "No semantic index found yet. Run `python build_index.py` "
                    "once first, then try again."
                )
            }
        ]

    data = np.load(path, allow_pickle=True)
    model = _get_model()
    query_embedding = model.encode([query], normalize_embeddings=True)[0]

    # Vectors are normalized, so a dot product is the cosine similarity.
    similarities = data["embeddings"] @ query_embedding
    top_indices = np.argsort(-similarities)[:top_k]

    return [
        {
            "id": str(data["ids"][i]),
            "title": str(data["titles"][i]),
            "updated_time": int(data["updated_times"][i]),
            "preview": str(data["previews"][i]),
            "similarity": round(float(similarities[i]), 3),
        }
        for i in top_indices
    ]
