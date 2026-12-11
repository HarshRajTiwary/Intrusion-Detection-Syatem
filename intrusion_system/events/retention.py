"""Storage retention manager: disk space monitoring and automated safe evidence pruning."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Optional

from intrusion_system.events.database import EventDatabase
from intrusion_system.events.storage import event_path


@dataclass
class StorageStatus:
    total_bytes: int
    used_bytes: int
    free_bytes: int
    used_percent: float
    free_mb: float
    is_critical: bool = False
    is_warning: bool = False


class RetentionManager:
    """Monitors disk usage and purges expired surveillance media to avoid out-of-space crashes."""

    def __init__(
        self,
        database: EventDatabase,
        evidence_dir: str | Path = "data/events",
        max_storage_usage_percent: float = 85.0,
        min_free_space_mb: float = 2048.0,
        retention_days: int = 14,
        logger: Optional[logging.Logger] = None,
        gallery_cleanup=None,
        recordings_dir: Optional[str | Path] = None,
        max_recordings_mb: float = 2048.0,
    ) -> None:
        self.database = database
        self.evidence_dir = Path(evidence_dir).resolve()
        self.max_storage_usage_percent = max_storage_usage_percent
        self.min_free_space_mb = min_free_space_mb
        self.retention_days = retention_days
        self.logger = logger or logging.getLogger(__name__)
        self.gallery_cleanup = gallery_cleanup
        self.recordings_dir = Path(recordings_dir).resolve() if recordings_dir else None
        self.max_recordings_mb = max(0.0, float(max_recordings_mb))

    def check_storage(self) -> StorageStatus:
        """Inspects disk capacity of the evidence storage volume."""
        check_path = self.evidence_dir
        while not check_path.exists():
            check_path = check_path.parent
        usage = shutil.disk_usage(str(check_path))
        used_pct = (usage.used / float(usage.total)) * 100.0
        free_mb = usage.free / (1024.0 * 1024.0)

        is_critical = free_mb < (self.min_free_space_mb / 2.0) or used_pct >= 99.0
        is_warning = is_critical or free_mb < self.min_free_space_mb or used_pct >= self.max_storage_usage_percent

        return StorageStatus(
            total_bytes=usage.total,
            used_bytes=usage.used,
            free_bytes=usage.free,
            used_percent=used_pct,
            free_mb=free_mb,
            is_critical=is_critical,
            is_warning=is_warning,
        )

    def prune_expired_events(self) -> int:
        """Removes events older than retention_days."""
        cutoff_dt = datetime.now(timezone.utc) - timedelta(days=self.retention_days)
        cutoff_str = cutoff_dt.isoformat()
        self.logger.info("Pruning surveillance events older than %s...", cutoff_str)

        deleted_count = 0
        batch_owner = getattr(self.gallery_cleanup, "__self__", None)
        has_batch = (
            batch_owner is not None
            and hasattr(batch_owner, "begin_gallery_batch")
            and hasattr(batch_owner, "end_gallery_batch")
        )
        if has_batch:
            batch_owner.begin_gallery_batch()
        try:
            for record in self._candidates(before=cutoff_str):
                if self._remove_evidence(record):
                    self.database.delete_event(record["event_id"])
                    deleted_count += 1
        finally:
            if has_batch:
                batch_owner.end_gallery_batch()

        self.logger.info("Pruning complete: %d event folders removed.", deleted_count)
        return deleted_count

    def _candidates(self, before=None):
        cursor = None
        while True:
            batch = self.database.query_retention_candidates(after=cursor, before=before)
            if not batch:
                return
            for record in batch:
                cursor = (record["timestamp_utc"], record["event_id"])
                yield record

    def _remove_evidence(self, record) -> bool:
        try:
            path = event_path(self.evidence_dir, Path(record["evidence_dir"]), record["event_id"])
            if self.gallery_cleanup is not None and not self.gallery_cleanup(record["event_id"]):
                raise OSError("Gallery cleanup incomplete; retain database record for retry")
            if path.exists():
                if not path.is_dir():
                    raise ValueError("Evidence path is not a directory")
                shutil.rmtree(path)
            return True
        except (OSError, ValueError) as exc:
            self.logger.error("Evidence retained for %s: %s", record["event_id"], exc)
            return False

    def prune_recordings(
        self,
        max_mb: Optional[float] = None,
        active_partial: Optional[str | Path] = None,
        min_partial_age_sec: float = 120.0,
    ) -> int:
        """Removes orphaned .partial.mp4 files and caps completed recordings to max_mb."""
        if self.recordings_dir is None or not self.recordings_dir.is_dir():
            return 0
        rec_dir = self.recordings_dir
        active_resolved = Path(active_partial).resolve() if active_partial else None
        limit_bytes = int((self.max_recordings_mb if max_mb is None else max(0.0, float(max_mb))) * 1024 * 1024)
        now = time.time()
        deleted = 0

        # 1. Remove orphaned partial files (stale or empty 44-byte MP4 headers)
        for p in sorted(rec_dir.iterdir()):
            if p.is_symlink() or not p.is_file() or p.resolve().parent != rec_dir:
                continue
            if p.name.startswith(".") and p.name.endswith(".partial.mp4"):
                if active_resolved is not None and p.resolve() == active_resolved:
                    continue
                try:
                    st = p.stat()
                    age = now - st.st_mtime
                    if st.st_size <= 128 or age >= min_partial_age_sec:
                        p.unlink(missing_ok=True)
                        deleted += 1
                        self.logger.info("Removed orphaned partial recording: %s (%.1f MB)", p.name, st.st_size / (1024.0 * 1024.0))
                except OSError as exc:
                    self.logger.warning("Could not prune partial recording %s: %s", p.name, exc)

        # 2. Enforce rolling size cap on completed .mp4 recordings (oldest first)
        completed: list[tuple[float, int, Path]] = []
        total_bytes = 0
        for p in rec_dir.iterdir():
            if p.is_symlink() or not p.is_file() or p.resolve().parent != rec_dir:
                continue
            if p.suffix.lower() == ".mp4" and not p.name.startswith("."):
                if active_resolved is not None and p.resolve() == active_resolved:
                    continue
                try:
                    st = p.stat()
                    completed.append((st.st_mtime, st.st_size, p))
                    total_bytes += st.st_size
                except OSError:
                    pass

        completed.sort(key=lambda item: item[0])
        for _, sz, p in completed:
            if total_bytes <= limit_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total_bytes -= sz
                deleted += 1
                self.logger.info("Pruned old recording %s (%.1f MB) to enforce %d MB cap",
                                 p.name, sz / (1024.0 * 1024.0), int(limit_bytes / (1024 * 1024)))
            except OSError as exc:
                self.logger.warning("Could not delete old recording %s: %s", p.name, exc)

        return deleted

    def enforce_recordings_budget(self, active_partial: Optional[str | Path] = None) -> int:
        """Enforces both the recordings size cap and overall volume free-space threshold."""
        if self.recordings_dir is None or not self.recordings_dir.is_dir():
            return 0
        deleted = self.prune_recordings(max_mb=self.max_recordings_mb, active_partial=active_partial)
        active_resolved = Path(active_partial).resolve() if active_partial else None
        status = self.check_storage()
        if not status.is_warning:
            return deleted

        candidates: list[tuple[float, int, Path]] = []
        for p in self.recordings_dir.iterdir():
            if p.is_symlink() or not p.is_file() or p.resolve().parent != self.recordings_dir:
                continue
            if p.suffix.lower() == ".mp4" and not p.name.startswith("."):
                if active_resolved is not None and p.resolve() == active_resolved:
                    continue
                try:
                    candidates.append((p.stat().st_mtime, p.stat().st_size, p))
                except OSError:
                    pass
        candidates.sort(key=lambda item: item[0])

        for _, sz, p in candidates:
            status = self.check_storage()
            if not status.is_warning:
                break
            try:
                p.unlink(missing_ok=True)
                deleted += 1
                self.logger.warning("Emergency recording prune: deleted %s (%.1f MB)", p.name, sz / (1024.0 * 1024.0))
            except OSError as exc:
                self.logger.warning("Failed emergency delete of %s: %s", p.name, exc)

        return deleted

    def enforce_disk_budget(self) -> bool:
        """Checks disk status and performs emergency pruning if free space is dangerously low."""
        status = self.check_storage()
        if not status.is_warning:
            return True

        self.logger.warning(
            "Disk storage warning: Used=%.1f%%, Free=%.1fMB (Threshold: %.1f%%, %dMB)",
            status.used_percent,
            status.free_mb,
            self.max_storage_usage_percent,
            int(self.min_free_space_mb),
        )

        # First reclaim space from orphaned/old recordings if configured
        if self.recordings_dir is not None:
            rec_deleted = self.enforce_recordings_budget()
            if rec_deleted > 0:
                status = self.check_storage()
                if not status.is_warning:
                    return True

        # Emergency cleanup: retrieve oldest events until free space restored
        pruned_count = 0
        batch_owner = getattr(self.gallery_cleanup, "__self__", None)
        has_batch = (
            batch_owner is not None
            and hasattr(batch_owner, "begin_gallery_batch")
            and hasattr(batch_owner, "end_gallery_batch")
        )
        if has_batch:
            batch_owner.begin_gallery_batch()
        try:
            for ev in self._candidates():
                status = self.check_storage()
                if not status.is_warning:
                    break
                if self._remove_evidence(ev):
                    pruned_count += 1
                    self.database.update_status(ev["event_id"], status="PRUNED_EMERGENCY", error_msg="Pruned for disk space")
        finally:
            if has_batch:
                batch_owner.end_gallery_batch()

        self.logger.info("Emergency disk prune finished: %d events deleted.", pruned_count)
        return not self.check_storage().is_critical
