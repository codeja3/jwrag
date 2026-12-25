import threading
from pathlib import Path
from typing import Callable, Dict, Optional

from loguru import logger
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from jwrag.interfaces import IDirectoryWatcher
from jwrag.sync_manager import IndexSyncManager


class _WatcherEventHandler(FileSystemEventHandler):
    """Watchdog event handler translating OS events through IndexSyncManager with optional debouncing."""

    def __init__(
        self,
        sync_manager: IndexSyncManager,
        callback: Callable[[str, Path], None],
        debounce_seconds: float = 0.0,
    ) -> None:
        super().__init__()
        self._sync_manager = sync_manager
        self._callback = callback
        self._debounce_seconds = debounce_seconds
        self._timer_lock = threading.Lock()
        self._pending_timers: Dict[str, threading.Timer] = {}

    def cancel_pending(self) -> None:
        """Cancels any pending debounced event timers."""
        with self._timer_lock:
            for timer in self._pending_timers.values():
                timer.cancel()
            self._pending_timers.clear()

    def on_any_event(self, event: FileSystemEvent) -> None:
        try:
            if event.is_directory:
                return

            if event.event_type == "moved":
                src_path = Path(str(event.src_path))
                dest_path_raw = getattr(event, "dest_path", None)
                self._dispatch("deleted", src_path)
                if dest_path_raw:
                    self._dispatch("created", Path(str(dest_path_raw)))
                return

            filepath = Path(str(event.src_path))

            # Handle race condition where a file is deleted during modification
            if not filepath.exists() and event.event_type == "modified":
                self._dispatch("deleted", filepath)
                return

            self._dispatch(event.event_type, filepath)
        except Exception as e:
            logger.error(f"Error handling file event {event.event_type} for {event.src_path}: {e}")

    def _dispatch(self, event_type: str, filepath: Path) -> None:
        if self._debounce_seconds <= 0.0:
            self._process(event_type, filepath)
            return

        key = str(filepath)
        with self._timer_lock:
            existing = self._pending_timers.pop(key, None)
            if existing is not None:
                existing.cancel()
            timer = threading.Timer(self._debounce_seconds, self._run_debounced, args=(event_type, filepath))
            timer.daemon = True
            self._pending_timers[key] = timer
            timer.start()

    def _run_debounced(self, event_type: str, filepath: Path) -> None:
        with self._timer_lock:
            self._pending_timers.pop(str(filepath), None)
        self._process(event_type, filepath)

    def _process(self, event_type: str, filepath: Path) -> None:
        action = self._sync_manager.process_event(event_type, filepath)
        if action == "upsert":
            self._callback("modified", filepath)
        elif action == "delete":
            self._callback("deleted", filepath)


class DirectoryWatcher(IDirectoryWatcher):
    """Watches a directory for file system events and triggers synchronization callbacks."""

    def __init__(self, debounce_seconds: float = 0.0, recursive: bool = True) -> None:
        self._observer = Observer()
        self._sync_manager = IndexSyncManager()
        self._debounce_seconds = debounce_seconds
        self._recursive = recursive
        self._callback: Optional[Callable[[str, Path], None]] = None
        self._directory_path: Optional[Path] = None
        self._handler: Optional[_WatcherEventHandler] = None

    def seed_hash(self, filepath: Path, file_hash: str) -> None:
        """Seeds the known hash for an already-indexed file to avoid redundant re-indexing."""
        self._sync_manager.seed_hash(filepath, file_hash)

    def start(self, directory_path: Path, callback: Callable[[str, Path], None]) -> None:
        """Starts watching the target directory.

        Args:
            directory_path: The Path of the directory to monitor.
            callback: Function to invoke. Signature: callback(event_type: str, file_path: Path)
                      event_type can be 'created', 'modified', or 'deleted'.
        """
        self._directory_path = directory_path
        self._callback = callback
        self._handler = _WatcherEventHandler(
            sync_manager=self._sync_manager,
            callback=callback,
            debounce_seconds=self._debounce_seconds,
        )

        self._observer.schedule(self._handler, str(directory_path), recursive=self._recursive)
        self._observer.start()
        logger.info(f"Started watching directory: {directory_path}")

    def stop(self) -> None:
        """Stops watching the directory and cancels pending debounced timers."""
        if self._handler is not None:
            self._handler.cancel_pending()
        if self._observer.is_alive():
            self._observer.stop()
            self._observer.join()
            logger.info("Stopped watching directory.")
