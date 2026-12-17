"""Transactional SQLite store for Live Camera sessions, recording segments, replay, retention, and audit."""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from microtrack.telemetry.storage import RunMetadataStore

PUBLIC_PRESET_STREAMS: dict[str, dict[str, str]] = {
    "caltrans_sr4_lonetree": {
        "name": "SR-4 at Lone Tree Way (Antioch, CA)",
        "stream_url": "https://wzmedia.dot.ca.gov/D4/W4_at_Lone_Tree_Way.stream/playlist.m3u8",
        "attribution": "California Source · Caltrans District 4 (CWWP2)",
    },
    "caltrans_i280_us101": {
        "name": "I-280 at US-101 Interchange (San Francisco, CA)",
        "stream_url": "https://wzmedia.dot.ca.gov/D4/N280_at_JCT_101.stream/playlist.m3u8",
        "attribution": "California Source · Caltrans District 4 (CWWP2)",
    },
}


def mask_rtsp_uri(raw_uri: str | None) -> tuple[str | None, str | None, str | None]:
    """Validate RTSP URI against approved hosts and strip credentials before storage/display."""
    if not raw_uri:
        return None, None, None
    parsed = urlparse(raw_uri.strip())
    if parsed.scheme not in ("rtsp", "rtsps"):
        raise ValueError("Only rtsp:// or rtsps:// URIs are permitted for network cameras.")
    host = parsed.hostname or ""
    if not host:
        raise ValueError("Network camera URI must include a valid hostname.")

    allow_raw = os.getenv("MICROTRACK_RTSP_ALLOWLIST", "127.0.0.1,localhost,192.168.,10.")
    allow_items = [a.strip().lower() for a in allow_raw.split(",") if a.strip()]
    host_l = host.lower()
    if not any(host_l == a or (a.endswith(".") and host_l.startswith(a) and host_l.replace(".", "").isdigit()) for a in allow_items):
        raise ValueError(f"Camera host '{host}' is not in MICROTRACK_RTSP_ALLOWLIST.")

    # Never persist or return raw password/username in source_uri_masked
    port_part = f":{parsed.port}" if parsed.port else ""
    masked = f"{parsed.scheme}://***@{host}{port_part}{parsed.path or ''}"
    cred_ref = f"env:MICROTRACK_CAM_CRED_{host_l.replace('.', '_')}" if (parsed.username or parsed.password) else None
    return masked, cred_ref, host


class LiveReplayStore:
    """Manages cameras, live sessions, recording segments, tracks, exports, retention, and audit logs."""

    def __init__(self, run_store: RunMetadataStore, media_dir: Path) -> None:
        self.run_store = run_store
        self.media_dir = media_dir
        self._retention_lock = threading.RLock()
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_defaults()

    def _connect(self):
        return self.run_store._connect()

    def _ensure_defaults(self) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO retention_settings (id, max_age_hours, max_storage_mb, updated_at_utc)
                VALUES (1, 168, 4096, ?)
                """,
                (now,),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO cameras (camera_id, name, source_type, source_uri_masked, credentials_ref, approved_host, created_at)
                VALUES ('browser_default', 'Browser / Attached Camera', 'browser', NULL, NULL, 'localhost', ?)
                """,
                (now,),
            )
            for cid, meta in PUBLIC_PRESET_STREAMS.items():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO cameras (camera_id, name, source_type, source_uri_masked, credentials_ref, approved_host, created_at)
                    VALUES (?, ?, 'public_hls', 'California Source · Caltrans District 4 (CWWP2)', NULL, 'wzmedia.dot.ca.gov', ?)
                    """,
                    (cid, meta["name"], now),
                )

    def log_audit(self, event_type: str, target_id: str | None = None, detail: dict[str, Any] | None = None, actor: str = "system") -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_events (event_type, actor, target_id, detail_json, created_at_utc) VALUES (?, ?, ?, ?, ?)",
                (event_type, actor, target_id, json.dumps(detail or {}), now),
            )

    def list_audit_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # ---------- Cameras ----------
    def list_cameras(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT camera_id, name, source_type, source_uri_masked, approved_host, created_at
                FROM cameras
                WHERE source_type != 'chennai_rtsp'
                  AND camera_id NOT LIKE 'chennai_%'
                  AND camera_id != 'caltrans_i280_6th'
                ORDER BY created_at ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def register_camera(self, camera_id: str, name: str, source_type: str, raw_uri: str | None = None) -> dict[str, Any]:
        masked: str | None = None
        cred_ref: str | None = None
        host: str | None = "localhost"
        if source_type == "rtsp":
            if not raw_uri:
                raise ValueError("Provide an approved RTSP stream address.")
            masked, cred_ref, host = mask_rtsp_uri(raw_uri)
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cameras (camera_id, name, source_type, source_uri_masked, credentials_ref, approved_host, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id) DO UPDATE SET
                    name=excluded.name, source_type=excluded.source_type,
                    source_uri_masked=excluded.source_uri_masked,
                    credentials_ref=excluded.credentials_ref, approved_host=excluded.approved_host
                """,
                (camera_id, name, source_type, masked, cred_ref, host, now),
            )
        self.log_audit("camera_registered", camera_id, {"source_type": source_type, "host": host})
        return {"camera_id": camera_id, "name": name, "source_type": source_type, "source_uri_masked": masked, "approved_host": host, "created_at": now}

    def get_camera(self, camera_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT camera_id, name, source_type, source_uri_masked, approved_host, created_at FROM cameras WHERE camera_id = ?",
                (camera_id,),
            ).fetchone()
        return dict(row) if row else None

    # ---------- Live Sessions ----------
    def create_session(self, session_id: str, camera_id: str, recording_enabled: bool, config: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO live_sessions (session_id, camera_id, status, recording_enabled, started_at_utc, config_json)
                VALUES (?, ?, 'active', ?, ?, ?)
                """,
                (session_id, camera_id, 1 if recording_enabled else 0, now, json.dumps(config)),
            )
        self.log_audit("live_session_started", session_id, {"camera_id": camera_id, "recording_enabled": recording_enabled})
        return self.get_session(session_id)  # type: ignore[return-value]

    def update_session_metrics(
        self,
        session_id: str,
        processed_frames: int,
        dropped_inference_frames: int,
        capture_gaps: int,
        clock_discontinuities: int,
        avg_overlay_delay_ms: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE live_sessions
                SET processed_frames = ?, dropped_inference_frames = ?, capture_gaps = ?,
                    clock_discontinuities = ?, avg_overlay_delay_ms = ?
                WHERE session_id = ?
                """,
                (processed_frames, dropped_inference_frames, capture_gaps, clock_discontinuities, avg_overlay_delay_ms, session_id),
            )

    def stop_session(self, session_id: str, status: str = "stopped", error_message: str | None = None) -> dict[str, Any] | None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE live_sessions SET status = ?, ended_at_utc = ?, error_message = ? WHERE session_id = ?",
                (status, now, error_message, session_id),
            )
        self.log_audit("live_session_stopped", session_id, {"status": status, "error": error_message})
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM live_sessions WHERE session_id = ?", (session_id,)).fetchone()
        return dict(row) if row else None

    def list_sessions(self, camera_id: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if camera_id:
                rows = conn.execute(
                    "SELECT * FROM live_sessions WHERE camera_id = ? ORDER BY started_at_utc DESC LIMIT ?",
                    (camera_id, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM live_sessions ORDER BY started_at_utc DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # ---------- Recording Segments ----------
    def create_writing_segment(
        self,
        segment_id: str,
        camera_id: str,
        session_id: str,
        start_ts_utc: str,
        storage_key: str,
        fps: float,
        width: int,
        height: int,
        codec: str = "avc1",
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO recording_segments (
                    segment_id, camera_id, session_id, start_ts_utc, end_ts_utc,
                    frame_count, fps, width, height, storage_key, codec, checksum_sha256, byte_size, status, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, '', 0, 'writing', ?)
                """,
                (segment_id, camera_id, session_id, start_ts_utc, start_ts_utc, fps, width, height, storage_key, codec, now),
            )

    def finalize_segment(
        self,
        segment_id: str,
        end_ts_utc: str,
        frame_count: int,
        checksum_sha256: str,
        byte_size: int,
        codec: str,
        status: str = "ready",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE recording_segments
                SET end_ts_utc = ?, frame_count = ?, checksum_sha256 = ?, byte_size = ?, codec = ?, status = ?
                WHERE segment_id = ?
                """,
                (end_ts_utc, frame_count, checksum_sha256, byte_size, codec, status, segment_id),
            )

    def save_recording_frames(self, segment_id: str, frames: list[tuple[int, str]]) -> None:
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO recording_frames VALUES (?, ?, ?, ?)",
                [(segment_id, offset, frame_idx, ts) for offset, (frame_idx, ts) in enumerate(frames)],
            )

    def segment_capture_frames(self, segment_id: str) -> dict[int, tuple[int, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT frame_offset, frame_idx, capture_ts_utc FROM recording_frames WHERE segment_id = ?",
                (segment_id,),
            ).fetchall()
        return {row[0]: (row[1], row[2]) for row in rows}

    def segment_tracks(self, session_id: str, segment_id: str) -> dict[int, list[dict[str, Any]]]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT t.* FROM recording_frames f JOIN live_tracks t
                   ON t.session_id = ? AND t.frame_idx = f.frame_idx
                   WHERE f.segment_id = ? ORDER BY f.frame_offset, t.track_id""",
                (session_id, segment_id),
            ).fetchall()
        tracks: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            tracks.setdefault(row["frame_idx"], []).append(dict(row))
        return tracks

    def get_segment(self, segment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM recording_segments WHERE segment_id = ?", (segment_id,)).fetchone()
        return dict(row) if row else None

    def query_overlapping_segments(self, camera_id: str, start_ts_utc: str, end_ts_utc: str, include_incomplete: bool = False) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if include_incomplete:
                rows = conn.execute(
                    """
                    SELECT * FROM recording_segments
                    WHERE camera_id = ? AND start_ts_utc < ? AND end_ts_utc > ?
                    ORDER BY start_ts_utc ASC
                    """,
                    (camera_id, end_ts_utc, start_ts_utc),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM recording_segments
                    WHERE camera_id = ? AND status = 'ready' AND start_ts_utc < ? AND end_ts_utc > ?
                    ORDER BY start_ts_utc ASC
                    """,
                    (camera_id, end_ts_utc, start_ts_utc),
                ).fetchall()
        return [dict(r) for r in rows]

    # ---------- Live Tracks & Events ----------
    def insert_live_tracks(self, rows: list[tuple[Any, ...]]) -> None:
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO live_tracks (
                    session_id, camera_id, frame_idx, capture_ts_utc, track_id, public_id,
                    class_name, identity_state, motion_state, provenance,
                    x1, y1, x2, y2, vx, vy, health_score, missed_frames
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def insert_live_events(self, rows: list[tuple[Any, ...]]) -> None:
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO live_track_events (
                    session_id, frame_idx, capture_ts_utc, track_id, public_id, event_type, reason, confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def query_live_tracks_in_range(self, camera_id: str, start_ts_utc: str, end_ts_utc: str, limit: int = 10000) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM live_tracks
                WHERE camera_id = ? AND capture_ts_utc >= ? AND capture_ts_utc < ?
                ORDER BY capture_ts_utc ASC, frame_idx ASC, track_id ASC
                LIMIT ?
                """,
                (camera_id, start_ts_utc, end_ts_utc, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------- Export Jobs ----------
    def analyze_track_range(self, camera_id: str, start_utc: str, end_utc: str) -> dict[str, Any]:
        with self._connect() as conn:
            grouped = conn.execute(
                """SELECT session_id, track_id, MAX(public_id) AS public_id,
                          MIN(class_name) AS class_name,
                          MIN(capture_ts_utc) AS first_seen, MAX(capture_ts_utc) AS last_seen,
                          COUNT(*) AS observations
                   FROM live_tracks
                   WHERE camera_id = ? AND capture_ts_utc >= ? AND capture_ts_utc < ?
                   GROUP BY session_id, track_id
                   ORDER BY observations DESC, session_id, track_id""",
                (camera_id, start_utc, end_utc),
            )
            classes: dict[str, int] = {}
            tracks: list[dict[str, Any]] = []
            total_tracks = total_observations = 0
            for row in grouped:
                total_tracks += 1
                total_observations += row["observations"]
                label = row["class_name"]
                classes[label] = classes.get(label, 0) + 1
                if len(tracks) < 20:
                    tracks.append(dict(row))
        return {
            "unique_tracks": total_tracks,
            "observations": total_observations,
            "classes": [{"name": name, "tracks": count} for name, count in sorted(classes.items())],
            "tracks": tracks,
        }

    def create_export_job(
        self,
        export_id: str,
        camera_id: str,
        start_ts_utc: str,
        end_ts_utc: str,
        timezone: str,
        include_overlays: bool,
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        with self._retention_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO export_jobs (
                    export_id, camera_id, start_ts_utc, end_ts_utc, timezone, include_overlays,
                    status, progress, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', 0.0, ?, ?)
                """,
                (export_id, camera_id, start_ts_utc, end_ts_utc, timezone, 1 if include_overlays else 0, now, now),
            )
        return self.get_export_job(export_id)  # type: ignore[return-value]

    def update_export_job(self, export_id: str, **fields: Any) -> bool:
        if not fields:
            return False
        fields["updated_at_utc"] = datetime.now(UTC).isoformat()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [export_id]
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE export_jobs SET {cols} WHERE export_id = ? AND status IN ('pending', 'running')",
                vals,
            )
            return bool(cursor.rowcount > 0)

    def get_export_job(self, export_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM export_jobs WHERE export_id = ?", (export_id,)).fetchone()
        return dict(row) if row else None

    def cancel_export_job(self, export_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE export_jobs SET status = 'cancelled', updated_at_utc = ? WHERE export_id = ? AND status IN ('pending', 'running')",
                (datetime.now(UTC).isoformat(), export_id),
            )
        return bool(cur.rowcount > 0)

    def list_export_jobs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM export_jobs ORDER BY created_at_utc DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # ---------- Retention & Startup Reconciliation ----------
    def get_retention(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT max_age_hours, max_storage_mb, updated_at_utc FROM retention_settings WHERE id = 1").fetchone()
        return dict(row) if row else {"max_age_hours": 168, "max_storage_mb": 4096}

    def update_retention(self, max_age_hours: int, max_storage_mb: int) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE retention_settings SET max_age_hours = ?, max_storage_mb = ?, updated_at_utc = ? WHERE id = 1",
                (max_age_hours, max_storage_mb, now),
            )
        self.log_audit("retention_updated", "1", {"max_age_hours": max_age_hours, "max_storage_mb": max_storage_mb})
        return self.get_retention()

    def run_retention_cleanup(self) -> dict[str, Any]:
        with self._retention_lock:
            return self._run_retention_cleanup()

    def _run_retention_cleanup(self) -> dict[str, Any]:
        cfg = self.get_retention()
        cutoff = (datetime.now(UTC) - timedelta(hours=int(cfg["max_age_hours"]))).isoformat()
        max_bytes = int(cfg["max_storage_mb"]) * 1024 * 1024

        deleted = 0
        protected = 0
        with self._connect() as conn:
            active_exports = conn.execute(
                "SELECT camera_id, start_ts_utc, end_ts_utc FROM export_jobs WHERE status IN ('pending', 'running')"
            ).fetchall()
            segments = conn.execute("SELECT * FROM recording_segments WHERE status != 'writing' ORDER BY start_ts_utc ASC").fetchall()

        total_bytes = sum(int(s["byte_size"] or 0) for s in segments)
        for seg in segments:
            is_protected = any(
                exp["camera_id"] == seg["camera_id"] and seg["start_ts_utc"] < exp["end_ts_utc"] and seg["end_ts_utc"] > exp["start_ts_utc"]
                for exp in active_exports
            )
            expired = seg["end_ts_utc"] < cutoff
            over_quota = total_bytes > max_bytes
            if not expired and not over_quota:
                continue
            if is_protected:
                protected += 1
                continue
            fpath = self.media_dir / seg["storage_key"]
            if fpath.exists():
                fpath.unlink()
            with self._connect() as conn:
                conn.execute("DELETE FROM recording_segments WHERE segment_id = ?", (seg["segment_id"],))
            total_bytes -= int(seg["byte_size"] or 0)
            deleted += 1

        self.log_audit("retention_cleanup", None, {"deleted_segments": deleted, "protected_segments": protected})
        return {"deleted_segments": deleted, "protected_segments": protected, "remaining_bytes": max(0, total_bytes)}

    def reconcile_on_startup(self) -> dict[str, int]:
        """Reconcile interrupted sessions, incomplete/missing segments, and orphaned .tmp files."""
        now = datetime.now(UTC).isoformat()
        reconciled = {"interrupted_sessions": 0, "incomplete_segments": 0, "missing_segments": 0, "removed_tmp_files": 0}
        with self._connect() as conn:
            c1 = conn.execute(
                "UPDATE live_sessions SET status = 'interrupted', ended_at_utc = COALESCE(ended_at_utc, ?) WHERE status = 'active'",
                (now,),
            )
            reconciled["interrupted_sessions"] = c1.rowcount
            c2 = conn.execute(
                "UPDATE recording_segments SET status = 'incomplete' WHERE status = 'writing'"
            )
            reconciled["incomplete_segments"] = c2.rowcount
            conn.execute(
                "UPDATE export_jobs SET status = 'failed', error_message = 'Server restarted during export', updated_at_utc = ? WHERE status IN ('pending', 'running')",
                (now,),
            )
            ready_segs = conn.execute("SELECT segment_id, storage_key FROM recording_segments WHERE status = 'ready'").fetchall()

        missing_ids = []
        for s in ready_segs:
            if not (self.media_dir / s["storage_key"]).exists():
                missing_ids.append(s["segment_id"])
        if missing_ids:
            with self._connect() as conn:
                for sid in missing_ids:
                    conn.execute("UPDATE recording_segments SET status = 'missing' WHERE segment_id = ?", (sid,))
            reconciled["missing_segments"] = len(missing_ids)

        for tmp_file in self.media_dir.rglob("*.tmp.mp4"):
            try:
                tmp_file.unlink()
                reconciled["removed_tmp_files"] += 1
            except OSError:
                pass

        self.log_audit("startup_reconcile", None, reconciled)
        return reconciled
