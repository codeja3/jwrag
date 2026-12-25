import hashlib
import threading
from pathlib import Path
from typing import Dict, Optional


class IndexSyncManager:
    """Thread-safe manager for file hash state tracking and synchronization decisions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._file_hashes: Dict[str, str] = {}

    def seed_hash(self, filepath: Path, file_hash: str) -> None:
        """Seeds the known hash for a filepath (e.g., during startup directory sweep)."""
        with self._lock:
            self._file_hashes[str(filepath)] = file_hash

    def _compute_hash(self, filepath: Path) -> str:
        """Computes MD5 hash of a file's contents using streaming reads.

        Args:
            filepath: The path to the file to hash.

        Returns:
            Hexadecimal string representation of the MD5 hash, or empty string if unreadable.
        """
        hasher = hashlib.md5()
        try:
            with open(filepath, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()
        except (FileNotFoundError, PermissionError, IsADirectoryError):
            return ""

    def process_event(self, event_type: str, filepath: Path) -> Optional[str]:
        """Evaluates a filesystem event and returns the appropriate sync action.

        Args:
            event_type: One of 'created', 'modified', 'deleted', or 'moved'.
            filepath: The path to the affected file.

        Returns:
            'upsert' if the file should be indexed, 'delete' if it should be removed,
            or None if no action is needed.
        """
        filepath_str = str(filepath)

        if event_type == "created":
            current_hash = self._compute_hash(filepath)
            with self._lock:
                old_hash = self._file_hashes.get(filepath_str)
                self._file_hashes[filepath_str] = current_hash
                if old_hash is not None and old_hash == current_hash:
                    return None
            return "upsert"

        if event_type == "modified":
            current_hash = self._compute_hash(filepath)
            with self._lock:
                old_hash = self._file_hashes.get(filepath_str)
                if old_hash != current_hash:
                    self._file_hashes[filepath_str] = current_hash
                    return "upsert"
            return None

        if event_type == "deleted":
            with self._lock:
                self._file_hashes.pop(filepath_str, None)
            return "delete"

        return None
