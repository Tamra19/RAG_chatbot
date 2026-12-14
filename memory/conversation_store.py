import copy
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class ConversationStore:
    """
    Persists previous chat sessions to a JSON file so users can browse,
    reopen, search, and delete past conversations across restarts.
    """

    def __init__(self, storage_path: str | Path = "chat_history/conversations.json"):
        self.storage_path = Path(storage_path)

    @staticmethod
    def generate_id() -> str:
        """Generates a short unique identifier for a conversation session."""
        return uuid.uuid4().hex[:12]

    @staticmethod
    def derive_title(messages: List[Dict[str, Any]], max_length: int = 42) -> str:
        """Creates a concise title from the first user prompt."""
        for msg in messages:
            if msg.get("role") == "user":
                clean = " ".join(str(msg.get("content", "")).split())
                if not clean:
                    continue
                if len(clean) <= max_length:
                    return clean
                return clean[: max_length - 3].rstrip() + "..."
        return "New Chat"

    def _read_raw(self) -> List[Dict[str, Any]]:
        if not self.storage_path.exists():
            return []
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write_raw(self, conversations: List[Dict[str, Any]]) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.storage_path.with_suffix(".tmp")
        temp_path.write_text(
            json.dumps(conversations, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp_path.replace(self.storage_path)

    def load_all(self) -> List[Dict[str, Any]]:
        """Loads all saved conversations ordered from most recently updated to oldest."""
        conversations = self._read_raw()
        return sorted(
            conversations,
            key=lambda item: str(item.get("updated_at", "")),
            reverse=True,
        )

    def get(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Returns a single conversation record by ID, or None if not found."""
        for item in self._read_raw():
            if item.get("id") == conversation_id:
                return item
        return None

    def save_conversation(
        self,
        conversation_id: str,
        messages: List[Dict[str, Any]],
        previous_query: str = "",
        title: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Creates or updates a saved conversation. Empty conversations are not saved.
        Returns the saved record, or None if messages is empty.
        """
        if not messages:
            return None

        conversations = self._read_raw()
        now = datetime.now(timezone.utc).isoformat()
        existing = next((c for c in conversations if c.get("id") == conversation_id), None)

        created_at = existing.get("created_at", now) if existing else now
        resolved_title = (
            title
            or (existing.get("title") if existing else None)
            or self.derive_title(messages)
        )

        record: Dict[str, Any] = {
            "id": conversation_id,
            "title": resolved_title,
            "created_at": created_at,
            "updated_at": now,
            "previous_query": previous_query,
            "messages": copy.deepcopy(messages),
        }

        updated = [c for c in conversations if c.get("id") != conversation_id]
        updated.append(record)
        self._write_raw(updated)
        return record

    def delete_conversation(self, conversation_id: str) -> bool:
        """Deletes a conversation by ID. Returns True if a record was removed."""
        conversations = self._read_raw()
        remaining = [c for c in conversations if c.get("id") != conversation_id]
        if len(remaining) == len(conversations):
            return False
        self._write_raw(remaining)
        return True

    def clear_all(self) -> None:
        """Removes all saved conversations from disk."""
        self._write_raw([])
