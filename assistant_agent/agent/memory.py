"""Conversation storage kept separate from inference and routing."""

import json
import logging
import time
from pathlib import Path
from uuid import uuid4

from assistant_agent.config import EMBEDDING_DEVICE

from .state import Turn


logger = logging.getLogger(__name__)

CHUNK_CHARS = 700      # ~175 tokens for English, under the 256-token limit
CHUNK_OVERLAP = 100
MAX_CHUNKS = 8
MAX_CHUNKS_PER_FIELD = 4


class ConversationMemory:
    """Store complete turns in Chroma and retrieve them within one conversation."""

    def __init__(self, path: Path, recent_limit: int = 7, recall_limit: int = 5, *,
                 embedding_device: str = EMBEDDING_DEVICE):
        """Open the conversation collection without loading the embedding model yet."""
        import chromadb
        client = chromadb.PersistentClient(path=str(path))
        self.collection = client.get_or_create_collection(
            name="conversation_turns", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None,
        )
        self.chunks = client.get_or_create_collection(
            name="turn_chunks", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None,
        )
        self.recent_limit = recent_limit
        self.recall_limit = recall_limit
        self._embedding_device = embedding_device
        self._encoder = None

    def _chunks(self, turn: Turn) -> list[str]:
        """Split user text and reply text into overlapping windows, skipping replies that only quote history."""
        step = CHUNK_CHARS - CHUNK_OVERLAP
        reply = turn["reply"]
        texts = (turn["user"],) if reply.get("plain_text") else (turn["user"], reply["content"])
        parts: list[str] = []
        for text in texts:
            if text.strip():
                windows = [text[i:i + CHUNK_CHARS] for i in range(0, max(len(text) - CHUNK_OVERLAP, 1), step)]
                parts += windows[:MAX_CHUNKS_PER_FIELD]
        return parts

    def _embed(self, text: str) -> list[float]:
        """Prefer the configured device and fall back to CPU if CUDA cannot run embeddings."""
        if self._embedding_device == "cuda":
            from torch.cuda import OutOfMemoryError, is_available

            if self._encoder is None and not is_available():
                logger.warning("CUDA is unavailable for embeddings; using CPU")
            else:
                try:
                    return self._encode(text)
                except OutOfMemoryError:
                    logger.warning("CUDA ran out of memory for embeddings; using CPU")
            self._encoder = None
            self._embedding_device = "cpu"
        return self._encode(text)

    def _encode(self, text: str) -> list[float]:
        """Load the embedding model on first use and return a normalized vector."""
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer("all-MiniLM-L6-v2", device=self._embedding_device)
            logger.info("Embedding model loaded on %s", self._encoder.device)
        return self._encoder.encode(text, normalize_embeddings=True).tolist()

    def _recent(self, conversation_id: str) -> tuple[list[Turn], int | None]:
        """Load only the newest turn documents after sorting scoped timestamps."""
        records = self.collection.get(where={"conversation_id": conversation_id}, include=["metadatas"])
        pairs = sorted(zip(records["ids"], records["metadatas"]), key=lambda pair: pair[1]["time_ns"])
        if not pairs:
            return [], None
        latest = pairs[-self.recent_limit:]
        batch = self.collection.get(ids=[record_id for record_id, _ in latest], include=["documents"])
        documents = dict(zip(batch["ids"], batch["documents"]))
        turns = [json.loads(documents[record_id]) for record_id, _ in latest]
        return turns, latest[0][1]["time_ns"] if len(pairs) > len(latest) else None

    def recent(self, conversation_id: str) -> list[Turn]:
        """Return recent turns in chronological order, including after a restart."""
        return self._recent(conversation_id)[0]

    def history(self, conversation_id: str) -> list[Turn]:
        """Read the stored transcript in order, independent of embedding or prompt limits."""
        records = self.collection.get(
            where={"conversation_id": conversation_id}, include=["documents", "metadatas"],
        )
        ordered = sorted(
            zip(records["ids"], records["documents"], records["metadatas"]),
            key=lambda record: (record[2]["time_ns"], record[0]),
        )
        return [json.loads(document) for _, document, _ in ordered]

    def recall(self, conversation_id: str, question: str) -> tuple[list[Turn], list[Turn]]:
        recent, cutoff = self._recent(conversation_id)
        if cutoff is None:
            return recent, []
        try:
            hits = self.chunks.query(
                query_embeddings=[self._embed(question)],
                n_results=self.recall_limit * 4,   # several chunks may belong to one turn
                where={"$and": [{"conversation_id": conversation_id}, {"time_ns": {"$lt": cutoff}}]},
                include=["metadatas", "distances"],
            )
            best: dict[str, float] = {}
            for metadata, distance in zip(hits["metadatas"][0], hits["distances"][0]):
                if distance <= 0.55:
                    best.setdefault(metadata["turn_id"], distance)   # results arrive sorted by distance
            turn_ids = list(best)[:self.recall_limit]
            if not turn_ids:
                return recent, []
            batch = self.collection.get(ids=turn_ids, include=["documents", "metadatas"])
            ordered = sorted(zip(batch["metadatas"], batch["documents"]), key=lambda pair: pair[0]["time_ns"])
            remembered = [json.loads(document) for _, document in ordered]
        except Exception:
            logger.warning("Semantic recall unavailable; continuing with recent turns")
            remembered = []
        return recent, remembered

    def _index(self, turn_id: str, conversation_id: str, time_ns: int, turn: Turn) -> list[float]:
        """Embed each chunk of a turn; return the first vector for the turn record."""
        parts = self._chunks(turn) or [turn["user"] or " "]
        vectors = [self._embed(part) for part in parts]
        self.chunks.add(
            ids=[f"{turn_id}:{i}" for i in range(len(parts))],
            embeddings=vectors,
            documents=parts,
            metadatas=[{"conversation_id": conversation_id, "time_ns": time_ns, "turn_id": turn_id}] * len(parts),
        )
        return vectors[0]
    
    def remember(self, conversation_id: str, turn: Turn) -> None:
        turn_id, now = uuid4().hex, time.time_ns()
        first_vector = self._index(turn_id, conversation_id, now, turn)
        self.collection.add(
            ids=[turn_id],
            embeddings=[first_vector],  # required by Chroma; recall searches the chunk collection
            documents=[json.dumps(turn, ensure_ascii=False)],
            metadatas=[{"conversation_id": conversation_id, "time_ns": now}],
        )

    def clear(self, conversation_id: str) -> None:
        self.collection.delete(where={"conversation_id": conversation_id})
        self.chunks.delete(where={"conversation_id": conversation_id})

    def reindex(self) -> None:
        """Rebuild all chunk vectors from the stored turns."""
        existing = self.chunks.get()["ids"]
        if existing:
            self.chunks.delete(ids=existing)
        records = self.collection.get(include=["documents", "metadatas"])
        for turn_id, document, metadata in zip(records["ids"], records["documents"], records["metadatas"]):
            self._index(turn_id, metadata["conversation_id"], metadata["time_ns"], json.loads(document))
