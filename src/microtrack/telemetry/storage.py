"""Hybrid SQLite (transactional metadata) + Apache Arrow/Parquet (columnar telemetry) + Polars queries."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = 3

MIGRATIONS = [
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        source_filename TEXT NOT NULL,
        source_path TEXT NOT NULL,
        source_sha256 TEXT NOT NULL,
        config_json TEXT NOT NULL,
        config_sha256 TEXT NOT NULL,
        weights_sha256 TEXT NOT NULL,
        device TEXT NOT NULL,
        hardware_info TEXT NOT NULL,
        total_frames INTEGER NOT NULL DEFAULT 0,
        processed_frames INTEGER NOT NULL DEFAULT 0,
        achieved_fps REAL NOT NULL DEFAULT 0.0,
        wall_time_sec REAL NOT NULL DEFAULT 0.0,
        output_video_path TEXT,
        output_video_sha256 TEXT,
        telemetry_dir TEXT,
        error_message TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        completed_at TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
    CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);
    """,
    """
    CREATE TABLE IF NOT EXISTS cameras (
        camera_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        source_type TEXT NOT NULL,
        source_uri_masked TEXT,
        credentials_ref TEXT,
        approved_host TEXT,
        created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS live_sessions (
        session_id TEXT PRIMARY KEY,
        camera_id TEXT NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
        status TEXT NOT NULL,
        recording_enabled INTEGER NOT NULL DEFAULT 0,
        started_at_utc TEXT NOT NULL,
        ended_at_utc TEXT,
        clock_discontinuities INTEGER NOT NULL DEFAULT 0,
        capture_gaps INTEGER NOT NULL DEFAULT 0,
        dropped_inference_frames INTEGER NOT NULL DEFAULT 0,
        processed_frames INTEGER NOT NULL DEFAULT 0,
        avg_overlay_delay_ms REAL NOT NULL DEFAULT 0.0,
        config_json TEXT NOT NULL DEFAULT '{}',
        error_message TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_live_sessions_cam_start ON live_sessions(camera_id, started_at_utc DESC);

    CREATE TABLE IF NOT EXISTS recording_segments (
        segment_id TEXT PRIMARY KEY,
        camera_id TEXT NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
        session_id TEXT NOT NULL REFERENCES live_sessions(session_id) ON DELETE CASCADE,
        start_ts_utc TEXT NOT NULL,
        end_ts_utc TEXT NOT NULL,
        frame_count INTEGER NOT NULL DEFAULT 0,
        fps REAL NOT NULL DEFAULT 10.0,
        width INTEGER NOT NULL DEFAULT 1280,
        height INTEGER NOT NULL DEFAULT 720,
        storage_key TEXT NOT NULL,
        codec TEXT NOT NULL DEFAULT 'mp4v',
        checksum_sha256 TEXT NOT NULL DEFAULT '',
        byte_size INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL,
        created_at_utc TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_segments_cam_ts ON recording_segments(camera_id, start_ts_utc, end_ts_utc);
    CREATE INDEX IF NOT EXISTS idx_segments_session ON recording_segments(session_id, start_ts_utc);

    CREATE TABLE IF NOT EXISTS live_tracks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES live_sessions(session_id) ON DELETE CASCADE,
        camera_id TEXT NOT NULL,
        frame_idx INTEGER NOT NULL,
        capture_ts_utc TEXT NOT NULL,
        track_id INTEGER NOT NULL,
        public_id INTEGER,
        class_name TEXT NOT NULL,
        identity_state TEXT NOT NULL,
        motion_state TEXT NOT NULL,
        provenance TEXT NOT NULL,
        x1 REAL NOT NULL,
        y1 REAL NOT NULL,
        x2 REAL NOT NULL,
        y2 REAL NOT NULL,
        vx REAL NOT NULL,
        vy REAL NOT NULL,
        health_score REAL NOT NULL,
        missed_frames INTEGER NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_live_tracks_sess_ts ON live_tracks(session_id, capture_ts_utc, frame_idx);
    CREATE INDEX IF NOT EXISTS idx_live_tracks_cam_ts ON live_tracks(camera_id, capture_ts_utc);

    CREATE TABLE IF NOT EXISTS live_track_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES live_sessions(session_id) ON DELETE CASCADE,
        frame_idx INTEGER NOT NULL,
        capture_ts_utc TEXT NOT NULL,
        track_id INTEGER NOT NULL,
        public_id INTEGER,
        event_type TEXT NOT NULL,
        reason TEXT NOT NULL,
        confidence REAL
    );
    CREATE INDEX IF NOT EXISTS idx_live_events_sess_ts ON live_track_events(session_id, capture_ts_utc);

    CREATE TABLE IF NOT EXISTS export_jobs (
        export_id TEXT PRIMARY KEY,
        camera_id TEXT NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
        start_ts_utc TEXT NOT NULL,
        end_ts_utc TEXT NOT NULL,
        timezone TEXT NOT NULL,
        include_overlays INTEGER NOT NULL DEFAULT 1,
        status TEXT NOT NULL,
        progress REAL NOT NULL DEFAULT 0.0,
        actual_start_ts_utc TEXT,
        actual_end_ts_utc TEXT,
        gaps_json TEXT NOT NULL DEFAULT '[]',
        output_path TEXT,
        checksum_sha256 TEXT,
        byte_size INTEGER NOT NULL DEFAULT 0,
        error_message TEXT,
        created_at_utc TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_export_jobs_status ON export_jobs(status, created_at_utc DESC);

    CREATE TABLE IF NOT EXISTS retention_settings (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        max_age_hours INTEGER NOT NULL DEFAULT 168,
        max_storage_mb INTEGER NOT NULL DEFAULT 4096,
        updated_at_utc TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS audit_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_type TEXT NOT NULL,
        actor TEXT NOT NULL,
        target_id TEXT,
        detail_json TEXT NOT NULL DEFAULT '{}',
        created_at_utc TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_audit_events_ts ON audit_events(created_at_utc DESC);
    """,
    """
    CREATE TABLE IF NOT EXISTS recording_frames (
        segment_id TEXT NOT NULL REFERENCES recording_segments(segment_id) ON DELETE CASCADE,
        frame_offset INTEGER NOT NULL,
        frame_idx INTEGER NOT NULL,
        capture_ts_utc TEXT NOT NULL,
        PRIMARY KEY (segment_id, frame_offset)
    );
    CREATE INDEX IF NOT EXISTS idx_live_tracks_session_frame ON live_tracks(session_id, frame_idx);
    """,
]


class RunMetadataStore:
    """SQLite store for run lifecycle, hashes, and artifact paths."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(MIGRATIONS[0])
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            current_v = row["v"] if row and row["v"] is not None else 0
            if current_v < 1:
                conn.executescript(MIGRATIONS[1])
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (1, datetime.now(UTC).isoformat()),
                )
            if current_v < 2:
                conn.executescript(MIGRATIONS[2])
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (2, datetime.now(UTC).isoformat()),
                )

        with self._connect() as conn:
            if current_v < 3:
                conn.executescript(MIGRATIONS[3])
                conn.execute("INSERT OR IGNORE INTO schema_migrations VALUES (?, ?)", (3, datetime.now(UTC).isoformat()))

    def create_run(
        self,
        run_id: str,
        source_filename: str,
        source_path: str,
        source_sha256: str,
        config_json: str,
        config_sha256: str,
        weights_sha256: str,
        device: str,
        hardware_info: dict[str, Any],
        total_frames: int,
        telemetry_dir: str,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, status, source_filename, source_path, source_sha256,
                    config_json, config_sha256, weights_sha256, device, hardware_info,
                    total_frames, processed_frames, telemetry_dir, created_at, updated_at
                ) VALUES (?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    run_id,
                    source_filename,
                    source_path,
                    source_sha256,
                    config_json,
                    config_sha256,
                    weights_sha256,
                    device,
                    json.dumps(hardware_info),
                    total_frames,
                    telemetry_dir,
                    now,
                    now,
                ),
            )

    def update_progress(self, run_id: str, status: str, processed_frames: int, total_frames: int | None = None) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            if total_frames is not None:
                conn.execute(
                    "UPDATE runs SET status=?, processed_frames=?, total_frames=?, updated_at=? WHERE run_id=?",
                    (status, processed_frames, total_frames, now, run_id),
                )
            else:
                conn.execute(
                    "UPDATE runs SET status=?, processed_frames=?, updated_at=? WHERE run_id=?",
                    (status, processed_frames, now, run_id),
                )

    def mark_completed(
        self,
        run_id: str,
        processed_frames: int,
        achieved_fps: float,
        wall_time_sec: float,
        output_video_path: str,
        output_video_sha256: str,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status='completed', processed_frames=?, achieved_fps=?, wall_time_sec=?,
                    output_video_path=?, output_video_sha256=?, updated_at=?, completed_at=?
                WHERE run_id=?
                """,
                (
                    processed_frames,
                    achieved_fps,
                    wall_time_sec,
                    output_video_path,
                    output_video_sha256,
                    now,
                    now,
                    run_id,
                ),
            )

    def mark_failed(self, run_id: str, status: str, error_message: str) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET status=?, error_message=?, updated_at=?, completed_at=? WHERE run_id=?",
                (status, error_message, now, now, run_id),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            return dict(row) if row else None

    def list_runs(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_run(self, run_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM runs WHERE run_id=?", (run_id,))
            return cur.rowcount > 0


@dataclass
class ParquetTelemetryWriter:
    """Writes columnar run telemetry to ZSTD-compressed Parquet files via PyArrow."""

    telemetry_dir: Path

    def __post_init__(self) -> None:
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self._detections: list[dict[str, Any]] = []
        self._track_states: list[dict[str, Any]] = []
        self._track_events: list[dict[str, Any]] = []
        self._frame_metrics: list[dict[str, Any]] = []
        self._inference_regions: list[dict[str, Any]] = []

    def add_frame_telemetry(
        self,
        run_id: str,
        frame_idx: int,
        timestamp_sec: float,
        detections: list[dict[str, Any]],
        track_states: list[dict[str, Any]],
        track_events: list[dict[str, Any]],
        frame_metric: dict[str, Any],
        inference_regions: list[dict[str, Any]],
    ) -> None:
        for d in detections:
            self._detections.append({"run_id": run_id, "frame_idx": frame_idx, **d})
        for t in track_states:
            self._track_states.append({"run_id": run_id, "frame_idx": frame_idx, "timestamp_sec": timestamp_sec, **t})
        for e in track_events:
            self._track_events.append({"run_id": run_id, **e})
        self._frame_metrics.append({"run_id": run_id, "frame_idx": frame_idx, "timestamp_sec": timestamp_sec, **frame_metric})
        for r in inference_regions:
            self._inference_regions.append({"run_id": run_id, "frame_idx": frame_idx, **r})

    def _write_table(self, name: str, rows: list[dict[str, Any]], schema: pa.Schema) -> Path:
        out_path = self.telemetry_dir / f"{name}.parquet"
        tmp_path = self.telemetry_dir / f"{name}.tmp.parquet"
        table = pa.Table.from_pylist(rows, schema=schema) if rows else pa.Table.from_pylist([], schema=schema)
        pq.write_table(table, tmp_path, compression="zstd")
        tmp_path.replace(out_path)
        return out_path

    def flush_all(self, evaluation_rows: list[dict[str, Any]] | None = None) -> dict[str, Path]:
        det_schema = pa.schema([
            ("run_id", pa.string()),
            ("frame_idx", pa.int32()),
            ("det_idx", pa.int32()),
            ("class_id", pa.int32()),
            ("class_name", pa.string()),
            ("confidence", pa.float32()),
            ("x1", pa.float32()),
            ("y1", pa.float32()),
            ("x2", pa.float32()),
            ("y2", pa.float32()),
            ("is_tiny", pa.bool_()),
            ("source_pass", pa.string()),
        ])
        trk_schema = pa.schema([
            ("run_id", pa.string()),
            ("frame_idx", pa.int32()),
            ("timestamp_sec", pa.float64()),
            ("track_id", pa.int32()),
            ("public_id", pa.int32()),
            ("class_name", pa.string()),
            ("identity_state", pa.string()),
            ("motion_state", pa.string()),
            ("is_public", pa.bool_()),
            ("x1", pa.float32()),
            ("y1", pa.float32()),
            ("x2", pa.float32()),
            ("y2", pa.float32()),
            ("vx", pa.float32()),
            ("vy", pa.float32()),
            ("health_score", pa.float32()),
            ("missed_frames", pa.int32()),
            ("provenance", pa.string()),
        ])
        ev_schema = pa.schema([
            ("run_id", pa.string()),
            ("frame_idx", pa.int32()),
            ("timestamp_sec", pa.float64()),
            ("track_id", pa.int32()),
            ("public_id", pa.int32()),
            ("event_type", pa.string()),
            ("reason", pa.string()),
            ("cost", pa.float32()),
            ("confidence", pa.float32()),
            ("provenance", pa.string()),
        ])
        fm_schema = pa.schema([
            ("run_id", pa.string()),
            ("frame_idx", pa.int32()),
            ("timestamp_sec", pa.float64()),
            ("det_count", pa.int32()),
            ("tiny_det_count", pa.int32()),
            ("active_tracks", pa.int32()),
            ("public_moving_tracks", pa.int32()),
            ("stationary_suppressed", pa.int32()),
            ("occluded_tracks", pa.int32()),
            ("det_latency_ms", pa.float32()),
            ("tracker_latency_ms", pa.float32()),
            ("total_latency_ms", pa.float32()),
            ("scene_dx", pa.float32()),
            ("scene_dy", pa.float32()),
            ("scene_reliable", pa.bool_()),
        ])
        reg_schema = pa.schema([
            ("run_id", pa.string()),
            ("frame_idx", pa.int32()),
            ("region_id", pa.string()),
            ("x1", pa.int32()),
            ("y1", pa.int32()),
            ("x2", pa.int32()),
            ("y2", pa.int32()),
            ("reason", pa.string()),
            ("latency_ms", pa.float32()),
            ("det_count", pa.int32()),
        ])
        eval_schema = pa.schema([
            ("split", pa.string()),
            ("metric_name", pa.string()),
            ("metric_value", pa.float64()),
            ("notes", pa.string()),
        ])

        return {
            "detections": self._write_table("detections", self._detections, det_schema),
            "tracks": self._write_table("tracks", self._track_states, trk_schema),
            "track_events": self._write_table("track_events", self._track_events, ev_schema),
            "frame_metrics": self._write_table("frame_metrics", self._frame_metrics, fm_schema),
            "inference_regions": self._write_table("inference_regions", self._inference_regions, reg_schema),
            "evaluation": self._write_table("evaluation", evaluation_rows or [], eval_schema),
        }


def query_frame_metrics(telemetry_dir: Path) -> list[dict[str, Any]]:
    path = telemetry_dir / "frame_metrics.parquet"
    if not path.exists():
        return []
    return pl.scan_parquet(path).sort("frame_idx").collect().to_dicts()


def query_tracks_summary(telemetry_dir: Path) -> list[dict[str, Any]]:
    path = telemetry_dir / "tracks.parquet"
    if not path.exists():
        return []
    df = (
        pl.scan_parquet(path)
        .group_by("track_id")
        .agg([
            pl.col("public_id").drop_nulls().first().alias("public_id"),
            pl.col("class_name").last().alias("class_name"),
            pl.col("identity_state").last().alias("identity_state"),
            pl.col("motion_state").last().alias("motion_state"),
            pl.col("is_public").max().alias("is_public"),
            pl.col("frame_idx").min().alias("first_frame"),
            pl.col("frame_idx").max().alias("last_frame"),
            pl.len().alias("observed_or_predicted_frames"),
            pl.col("health_score").mean().alias("mean_health"),
            pl.col("missed_frames").max().alias("max_missed_frames"),
        ])
        .sort("track_id")
        .collect()
    )
    return df.to_dicts()


def query_track_events(telemetry_dir: Path, track_id: int | None = None, limit: int = 500) -> list[dict[str, Any]]:
    path = telemetry_dir / "track_events.parquet"
    if not path.exists():
        return []
    q = pl.scan_parquet(path)
    if track_id is not None:
        q = q.filter(pl.col("track_id") == track_id)
    return q.sort(["frame_idx", "track_id"]).limit(limit).collect().to_dicts()


def query_frame_inspector(telemetry_dir: Path, frame_idx: int) -> dict[str, Any]:
    det_path = telemetry_dir / "detections.parquet"
    trk_path = telemetry_dir / "tracks.parquet"
    ev_path = telemetry_dir / "track_events.parquet"
    reg_path = telemetry_dir / "inference_regions.parquet"

    dets = pl.scan_parquet(det_path).filter(pl.col("frame_idx") == frame_idx).collect().to_dicts() if det_path.exists() else []
    trks = pl.scan_parquet(trk_path).filter(pl.col("frame_idx") == frame_idx).collect().to_dicts() if trk_path.exists() else []
    evs = pl.scan_parquet(ev_path).filter(pl.col("frame_idx") == frame_idx).collect().to_dicts() if ev_path.exists() else []
    regs = pl.scan_parquet(reg_path).filter(pl.col("frame_idx") == frame_idx).collect().to_dicts() if reg_path.exists() else []
    return {
        "frame_idx": frame_idx,
        "detections": dets,
        "tracks": trks,
        "events": evs,
        "inference_regions": regs,
    }
