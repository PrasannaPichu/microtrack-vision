"""Blind-spot Intelligence (P1): spatial density, uncertainty, occlusion, and extra-inference heatmaps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def compute_spatial_heatmaps(
    telemetry_dir: Path,
    frame_w: int = 1280,
    frame_h: int = 720,
    grid_cols: int = 32,
    grid_rows: int = 18,
    fps: float = 10.0,
) -> dict[str, Any]:
    """Compute exposure-normalized spatial heatmaps from stored Parquet telemetry.

    Clearly separates raw counts from time-normalized rates (per second).
    """
    trk_path = telemetry_dir / "tracks.parquet"
    reg_path = telemetry_dir / "inference_regions.parquet"
    fm_path = telemetry_dir / "frame_metrics.parquet"

    total_frames = 1
    if fm_path.exists():
        total_frames = max(1, int(pl.scan_parquet(fm_path).select(pl.len()).collect().item()))
    exposure_sec = max(0.1, total_frames / max(1.0, fps))

    moving_counts = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    uncertainty_sum = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    uncertainty_n = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    occlusion_counts = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    extra_inf_counts = np.zeros((grid_rows, grid_cols), dtype=np.float64)

    cell_w = frame_w / float(grid_cols)
    cell_h = frame_h / float(grid_rows)

    if trk_path.exists():
        df_trk = pl.scan_parquet(trk_path).collect()
        for row in df_trk.iter_rows(named=True):
            cx = 0.5 * (row["x1"] + row["x2"])
            cy = 0.5 * (row["y1"] + row["y2"])
            col = int(np.clip(cx / cell_w, 0, grid_cols - 1))
            r = int(np.clip(cy / cell_h, 0, grid_rows - 1))

            if row["is_public"] and row["motion_state"] in ("moving", "temp_stopped"):
                moving_counts[r, col] += 1.0
            uncertainty_sum[r, col] += max(0.0, 1.0 - float(row["health_score"]))
            uncertainty_n[r, col] += 1.0
            if row["missed_frames"] > 0 or row["identity_state"] == "lost":
                occlusion_counts[r, col] += 1.0

    if reg_path.exists():
        df_reg = (
            pl.scan_parquet(reg_path)
            .filter(pl.col("region_id") != "full_frame")
            .collect()
        )
        for row in df_reg.iter_rows(named=True):
            c1 = int(np.clip(row["x1"] / cell_w, 0, grid_cols - 1))
            c2 = int(np.clip((row["x2"] - 1) / cell_w, 0, grid_cols - 1))
            r1 = int(np.clip(row["y1"] / cell_h, 0, grid_rows - 1))
            r2 = int(np.clip((row["y2"] - 1) / cell_h, 0, grid_rows - 1))
            extra_inf_counts[r1 : r2 + 1, c1 : c2 + 1] += 1.0

    uncertainty_avg = np.divide(
        uncertainty_sum,
        np.maximum(1.0, uncertainty_n),
    )

    return {
        "grid_cols": grid_cols,
        "grid_rows": grid_rows,
        "exposure_sec": round(exposure_sec, 2),
        "total_frames": total_frames,
        "note": "Values are heuristic spatial estimates; rates are normalized by exposure_sec.",
        "moving_density_rate_per_sec": np.round(moving_counts / exposure_sec, 3).tolist(),
        "uncertainty_estimate": np.round(uncertainty_avg, 3).tolist(),
        "occlusion_rate_per_sec": np.round(occlusion_counts / exposure_sec, 3).tolist(),
        "extra_inference_rate_per_sec": np.round(extra_inf_counts / exposure_sec, 3).tolist(),
    }
