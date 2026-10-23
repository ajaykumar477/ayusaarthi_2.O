"""Background scheduler for incremental Google Drive synchronization."""
import logging
import threading

from backend.app.core.config import get_settings
from backend.app.services.drive_ingestion import sync_google_drive

logger = logging.getLogger(__name__)
settings = get_settings()


class DriveSyncScheduler:
    """Run one incremental Drive sync at the configured interval."""

    def __init__(self):
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not settings.drive_sync_scheduler_enabled:
            logger.info("In-process Drive scheduler disabled; configure an external scheduler for reliable sync on Render Free")
            return
        if self._thread and self._thread.is_alive():
            return
        if not settings.google_drive_root_folder_id:
            logger.info("Google Drive scheduler disabled: root folder is not configured")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="google-drive-sync",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Google Drive scheduler started; interval=%d hours",
            settings.drive_sync_interval_hours,
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)
        self._thread = None

    def _run(self) -> None:
        interval_seconds = max(1, settings.drive_sync_interval_hours) * 60 * 60
        while not self._stop_event.is_set():
            try:
                result = sync_google_drive()
                logger.info("Scheduled Google Drive sync finished: %s", result)
            except Exception:
                logger.exception("Scheduled Google Drive sync failed")
            if self._stop_event.wait(interval_seconds):
                break
