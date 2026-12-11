#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Asynchronous Cloud Evidence Uploader & Local Storage Cleaner for Google Drive.

Automatically uploads captured intruder images, videos, and logs to Google Drive,
verifies remote integrity via rclone, and purges local files to guarantee zero
local disk storage accumulation on Jetson Nano.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
from typing import Optional


class CloudUploader:
    """Non-blocking queue worker that uploads files to Google Drive and deletes them after verification."""

    def __init__(
        self,
        remote_base: str = "gdrive:video_intrusion/Intrusion_Detection_System",
        max_queue_size: int = 500,
        verify_uploads: bool = True,
        delete_after_upload: bool = True,
        tpslimit: int = 2,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.remote_base = remote_base.rstrip("/")
        self.verify_uploads = verify_uploads
        self.delete_after_upload = delete_after_upload
        self.tpslimit = tpslimit
        self.logger = logger or logging.getLogger(__name__)

        self._queue: queue.Queue[tuple[Path, str, Optional[bool]]] = queue.Queue(maxsize=max_queue_size)
        self._pending: set[str] = set()
        self._pending_lock = threading.Lock()
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._rclone_bin = shutil.which("rclone") or str(Path.home() / ".local/bin/rclone")
        self._disabled = False

    def _rclone_available(self) -> bool:
        return os.path.exists(self._rclone_bin)

    def start(self) -> None:
        if self._running.is_set():
            return
        if not self._rclone_available():
            self._disabled = True
            with self._pending_lock:
                while not self._queue.empty():
                    try:
                        self._queue.get_nowait()
                        self._queue.task_done()
                    except queue.Empty:
                        break
                self._pending.clear()
            self.logger.warning("[CloudUploader] rclone binary not found at '%s'. Cloud sync disabled.", self._rclone_bin)
            return
        self._disabled = False

        self._running.set()
        self._thread = threading.Thread(target=self._worker, name="CloudUploaderWorker", daemon=True)
        self._thread.start()
        self.logger.info("[CloudUploader] Active: uploading evidence to %s (Auto-delete: %s)", self.remote_base, self.delete_after_upload)

    def stop(self, wait_seconds: float = 3.0) -> None:
        self._running.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=wait_seconds)

    def enqueue_file(
        self,
        local_path: str | Path,
        remote_subpath: Optional[str] = None,
        delete_local: Optional[bool] = None,
    ) -> bool:
        """Schedules a local file for cloud upload and optional local purging."""
        if self._disabled:
            return False
        p = Path(local_path).resolve()
        if not p.is_file():
            return False

        key = str(p)
        subpath = remote_subpath or p.name
        with self._pending_lock:
            if key in self._pending:
                return True
            try:
                self._queue.put_nowait((p, subpath, delete_local))
                self._pending.add(key)
                return True
            except queue.Full:
                self.logger.warning("[CloudUploader] Queue is full. Dropping upload task for %s", p.name)
                return False

    def _worker(self) -> None:
        while self._running.is_set() or not self._queue.empty():
            try:
                local_file, remote_subpath, delete_local = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                if not local_file.exists():
                    continue

                file_size = local_file.stat().st_size
                remote_target = f"{self.remote_base}/{remote_subpath.lstrip('/')}"

                # 1. Upload via rclone
                cmd = [
                    self._rclone_bin, "copyto",
                    str(local_file), remote_target,
                    "--tpslimit", str(self.tpslimit),
                    "--retries", "3",
                    "--timeout", "60s",
                ]
                proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=90.0)

                uploaded_ok = (proc.returncode == 0)

                # 2. Verify on remote if requested via lsjson
                if uploaded_ok and self.verify_uploads:
                    chk_cmd = [self._rclone_bin, "lsjson", remote_target]
                    chk_proc = subprocess.run(chk_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20.0)
                    uploaded_ok = False
                    if chk_proc.returncode == 0:
                        try:
                            items = json.loads(chk_proc.stdout.decode("utf-8", errors="ignore"))
                            if items and isinstance(items, list) and items[0].get("Size", 0) > 0:
                                uploaded_ok = True
                        except Exception:
                            uploaded_ok = False

                # 3. Safely delete local file to free storage when requested
                should_delete = self.delete_after_upload if delete_local is None else bool(delete_local)
                if uploaded_ok:
                    self.logger.info("[CloudUploader] Uploaded & Verified: %s -> %s (%.1f KB)", local_file.name, remote_target, file_size / 1024.0)
                    if should_delete:
                        try:
                            local_file.unlink(missing_ok=True)
                            self.logger.info("[CloudUploader] Local storage reclaimed: Deleted %s", local_file.name)
                        except Exception as del_err:
                            self.logger.warning("[CloudUploader] Could not delete %s: %s", local_file.name, del_err)
                else:
                    self.logger.error("[CloudUploader] Failed to upload %s (Exit: %d)", local_file.name, proc.returncode)

            except Exception as exc:
                self.logger.error("[CloudUploader] Error processing %s: %s", local_file.name, exc)
            finally:
                with self._pending_lock:
                    self._pending.discard(str(local_file))
                self._queue.task_done()

    def wait_until_empty(self, timeout: float = 30.0) -> bool:
        """Blocks until pending uploads in queue are finished."""
        end_time = time.monotonic() + timeout
        while not self._queue.empty() and time.monotonic() < end_time:
            time.sleep(0.5)
        return self._queue.empty()


# Global singleton instance
_cloud_uploader: Optional[CloudUploader] = None


def get_cloud_uploader(
    remote_base: str = "gdrive:video_intrusion/Intrusion_Detection_System",
    logger: Optional[logging.Logger] = None,
) -> CloudUploader:
    global _cloud_uploader
    if _cloud_uploader is None:
        _cloud_uploader = CloudUploader(remote_base=remote_base, logger=logger)
    elif logger is not None:
        _cloud_uploader.logger = logger
    return _cloud_uploader
