"""Motion Passport (P1) builder from stored Parquet telemetry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl


def build_motion_passport(telemetry_dir: Path, track_id: int) -> dict[str, Any] | None:
    """Build a session-local anonymous Motion Passport for a given track_id."""
    trk_path = telemetry_dir / "tracks.parquet"
    ev_path = telemetry_dir / "track_events.parquet"
    if not trk_path.exists():
        return None

    df_trk = (
        pl.scan_parquet(trk_path)
        .filter(pl.col("track_id") == track_id)
        .sort("frame_idx")
        .collect()
    )
    if df_trk.is_empty():
        return None

    rows = df_trk.to_dicts()
    events = (
        pl.scan_parquet(ev_path)
        .filter(pl.col("track_id") == track_id)
        .sort("frame_idx")
        .collect()
        .to_dicts()
        if ev_path.exists()
        else []
    )

    trajectory = [
        {
            "frame_idx": r["frame_idx"],
            "timestamp_sec": round(float(r["timestamp_sec"]), 2),
            "cx": round(0.5 * (r["x1"] + r["x2"]), 1),
            "cy": round(0.5 * (r["y1"] + r["y2"]), 1),
            "w": round(r["x2"] - r["x1"], 1),
            "h": round(r["y2"] - r["y1"], 1),
            "motion_state": r["motion_state"],
            "identity_state": r["identity_state"],
            "health_score": round(float(r["health_score"]), 3),
            "provenance": r["provenance"],
        }
        for r in rows
    ]

    return {
        "track_id": track_id,
        "public_id": next((r["public_id"] for r in rows if r["public_id"] is not None), None),
        "class_name": rows[-1]["class_name"],
        "is_public_moving": any(r["is_public"] for r in rows),
        "first_frame": rows[0]["frame_idx"],
        "last_frame": rows[-1]["frame_idx"],
        "duration_frames": len(rows),
        "mean_health_score": round(sum(float(r["health_score"]) for r in rows) / len(rows), 3),
        "occlusion_events": sum(1 for e in events if "lost" in e["event_type"]),
        "recovery_events": sum(1 for e in events if "recover" in e["event_type"]),
        "privacy_notice": "Session-local anonymous kinematic passport; no PII, plates, or cross-camera re-ID.",
        "trajectory": trajectory,
        "events": events,
    }
