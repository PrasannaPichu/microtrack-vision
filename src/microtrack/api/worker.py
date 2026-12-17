"""Bounded background worker for sequential run execution with safe cancellation."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from microtrack.config import PipelineConfig
from microtrack.detector.yolo_adapter import resolve_device
from microtrack.runner import collect_hardware_info, execute_pipeline_run
from microtrack.telemetry.storage import RunMetadataStore
from microtrack.video.ingest import probe_video


class BoundedRunWorker:
    """Single-worker executor preventing overlapping GPU/CPU exhaustion."""

    def __init__(self, store: RunMetadataStore) -> None:
        self.store = store
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="microtrack-worker")
        self._lock = threading.Lock()
        self._cancel_flags: dict[str, threading.Event] = {}

    def submit(
        self,
        run_id: str,
        source_video: Path,
        cfg: PipelineConfig,
        max_frames: int | None = None,
        show_debug_overlays: bool = False,
    ) -> None:
        meta = probe_video(source_video)
        est_frames = int(round(meta.duration_sec * cfg.video.target_fps))
        if max_frames is not None:
            est_frames = min(est_frames, max_frames)
        est_frames = max(1, est_frames)

        device = resolve_device(cfg.detector.device)
        hw_info = collect_hardware_info(device)
        telemetry_dir = cfg.data_dir / "runs" / run_id / "telemetry"

        self.store.create_run(
            run_id=run_id,
            source_filename=source_video.name,
            source_path=str(source_video),
            source_sha256=meta.sha256,
            config_json=json.dumps(cfg.model_dump(mode="json")),
            config_sha256=cfg.config_hash(),
            weights_sha256="pending",
            device=device,
            hardware_info=hw_info,
            total_frames=est_frames,
            telemetry_dir=str(telemetry_dir),
        )

        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_flags[run_id] = cancel_ev

        def _task() -> None:
            try:
                execute_pipeline_run(
                    source_video=source_video,
                    cfg=cfg,
                    run_id=run_id,
                    max_frames=max_frames,
                    show_debug_overlays=show_debug_overlays,
                    store=self.store,
                    cancel_check=cancel_ev.is_set,
                )
            except Exception as exc:
                row = self.store.get_run(run_id)
                if row and row["status"] not in ("failed", "cancelled"):
                    self.store.mark_failed(run_id, "failed", str(exc))
            finally:
                with self._lock:
                    self._cancel_flags.pop(run_id, None)

        self._executor.submit(_task)

    def cancel(self, run_id: str) -> bool:
        with self._lock:
            ev = self._cancel_flags.get(run_id)
            if ev is not None:
                ev.set()
                return True
        row = self.store.get_run(run_id)
        if row and row["status"] in ("queued", "running"):
            self.store.mark_failed(run_id, "cancelled", "Cancelled before execution")
            return True
        return False

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
