"""
memory.py — the system's LONG-TERM memory. Two complementary stores:

  PART 1 — EmailMemoryStore (ChromaDB, a vector database)
    Remembers resolved CASES. A vector DB stores text as lists of numbers
    ("embeddings") that capture meaning, so we can find semantically similar past
    emails even when the exact words differ. Used to give draft_reply real
    examples of how similar problems were resolved (the RAG pattern).

  PART 2 — ContactStore (a plain JSON file)
    Remembers WHO each customer is: name, customer id, VIP status, contact
    preferences, and facts we've learned. Human-readable, easy to inspect.

Both hide behind simple methods, so either could be swapped for another backend
later without changing any caller.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

# Anchor data files to the project root (this file's folder), so the system works
# no matter which directory you run it from, on any OS.
_BASE = Path(__file__).resolve().parent


# ===========================================================================
# PART 1 — EmailMemoryStore (ChromaDB): semantic memory of resolved cases
# ===========================================================================

class EmailMemoryStore:
    def __init__(self):
        # Default to <project>/memory/.chroma. If CHROMA_PERSIST_DIR is set to a
        # RELATIVE path, anchor it to the project root too, so the location is the
        # same no matter which directory the system is run from.
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", str(_BASE / "memory" / ".chroma"))
        if not os.path.isabs(persist_dir):
            persist_dir = str(_BASE / persist_dir)
        self.client = chromadb.PersistentClient(path=persist_dir)

        # DefaultEmbeddingFunction uses a small local AI model (all-MiniLM-L6-v2, ~80 MB).
        # It downloads automatically on first use. No API key required.
        ef = embedding_functions.DefaultEmbeddingFunction()

        self.collection = self.client.get_or_create_collection( #Built-in ChromaDB function
            name="resolved_email_cases",
            # ChromaDB types this as EmbeddingFunction[Embeddable], but
            # DefaultEmbeddingFunction is EmbeddingFunction[Documents]. The generic
            # is invariant, so the checker sees a mismatch. This is a limitation in
            # ChromaDB's own type hints — their source ignores the same warning here.
            embedding_function=ef,  # type: ignore
            metadata={"hnsw:space": "cosine"},
        )

    def add_resolved_case(self, email_id: str, text: str, metadata: dict):
        """Store a resolved email so future similar emails can learn from it."""
        self.collection.upsert(ids=[email_id], documents=[text], metadatas=[metadata])

    def find_similar(self, query: str, n: int = 3) -> list[dict]:
        """Return the n most semantically similar past cases."""
        # Nothing stored yet → nothing to find.
        if self.collection.count() == 0:
            return []

        # We can't ask for more results than we actually have stored.
        results = self.collection.query(
            query_texts=[query],
            n_results=min(n, self.collection.count()),
        )

        # ChromaDB lets you search several queries at once, so it wraps every field
        # in an OUTER list — one entry per query. We sent ONE query, so our results
        # are always at index [0]. (documents/metadatas are typed Optional, so
        # `or [[]]` keeps the type checker happy: None → [[]], then [0] → [].)
        if not results or not results.get("ids"):
            return []
        ids       = results["ids"][0]
        documents = (results["documents"] or [[]])[0]
        metadatas = (results["metadatas"] or [[]])[0]

        output = []
        for i in range(len(ids)):
            output.append({
                "id":       ids[i],
                "document": documents[i],
                "metadata": metadatas[i],
            })
        return output


# ===========================================================================
# PART 2 — ContactStore (JSON file): facts and preferences about each contact
#
# Stored as memory/contacts.json — one big dictionary keyed by email address.
# The public methods (get / all / remember) are the only way to touch it.
# ===========================================================================

class ContactStore:
    """A JSON-file-backed store of facts and preferences about each contact."""

    def __init__(self, path: str | Path = _BASE / "memory" / "contacts.json"):
        self._path = Path(path)
        # Load whatever is already saved on disk (or start empty on the first run).
        self._contacts = self._load()

    def _load(self) -> dict:
        """Read the JSON file into memory. Returns {} if the file doesn't exist yet."""
        if self._path.exists():
            return json.loads(self._path.read_text(encoding="utf-8"))
        return {}

    def _save(self) -> None:
        """Write the whole store back to disk as nicely-indented JSON."""
        self._path.parent.mkdir(parents=True, exist_ok=True)   # ensure memory/ exists
        text = json.dumps(self._contacts, indent=2, ensure_ascii=False)
        self._path.write_text(text, encoding="utf-8")

    def get(self, email_address: str) -> dict:
        """Return everything we know about this person, or {} if they're new."""
        return self._contacts.get(email_address, {})

    def all(self) -> dict:
        """Return a copy of the entire store (used for the demo summary table)."""
        return dict(self._contacts)

    def remember(
        self,
        email_address: str,
        name: str | None = None,
        customer_id: str | None = None,
        vip: bool | None = None,
        last_category: str | None = None,
        preferences: dict | None = None,
        fact: str | None = None,
    ) -> dict:
        """
        Create or update a contact record, then save the file.

        Only the arguments you actually pass are changed — anything left as None
        keeps its existing value, so we can update one field at a time.
        """
        record = self._contacts.get(email_address, {})

        # Update simple fields only if a new value was provided.
        if name is not None:
            record["name"] = name
        if customer_id is not None:
            record["customer_id"] = customer_id
        if vip is not None:
            record["vip"] = vip
        if last_category is not None:
            record["last_category"] = last_category

        # Merge preferences (a small dict) into any existing preferences.
        if preferences:
            existing_prefs = record.get("preferences", {})
            existing_prefs.update(preferences)
            record["preferences"] = existing_prefs

        # Append a new fact, avoiding duplicates.
        if fact:
            facts = record.get("facts", [])
            if fact not in facts:
                facts.append(fact)
            record["facts"] = facts

        record["last_seen"] = datetime.now(timezone.utc).isoformat()

        self._contacts[email_address] = record
        self._save()
        return record

    def count(self) -> int:
        """How many contacts we currently know about."""
        return len(self._contacts)
