"""Benchmark Apache Arrow/Parquet ZSTD throughput and Polars p95 query latency."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq


def benchmark_size(n_rows: int, tmp_dir: Path) -> dict:
    rng = np.random.default_rng(42)
    table = pa.table({
        "run_id": pa.array(["bench"] * n_rows, type=pa.string()),
        "frame_idx": pa.array(rng.integers(0, 3000, size=n_rows, dtype=np.int32)),
        "track_id": pa.array(rng.integers(1, 500, size=n_rows, dtype=np.int32)),
        "confidence": pa.array(rng.uniform(0.1, 0.99, size=n_rows).astype(np.float32)),
        "x1": pa.array(rng.uniform(0, 1200, size=n_rows).astype(np.float32)),
        "y1": pa.array(rng.uniform(0, 680, size=n_rows).astype(np.float32)),
    })

    out_path = tmp_dir / f"bench_{n_rows}.parquet"
    t0 = time.perf_counter()
    pq.write_table(table, out_path, compression="zstd")
    write_ms = (time.perf_counter() - t0) * 1000.0
    disk_bytes = out_path.stat().st_size

    # Verify row-count integrity and measure Polars lazy query p95
    latencies = []
    count_read = 0
    for _ in range(15):
        tq = time.perf_counter()
        df = (
            pl.scan_parquet(out_path)
            .filter(pl.col("confidence") >= 0.5)
            .group_by("track_id")
            .agg(pl.len().alias("n"))
            .collect()
        )
        latencies.append((time.perf_counter() - tq) * 1000.0)
        count_read = int(df["n"].sum())

    total_rows = int(pl.scan_parquet(out_path).select(pl.len()).collect().item())
    assert total_rows == n_rows

    return {
        "rows": n_rows,
        "write_ms": round(write_ms, 2),
        "rows_per_sec_write": round(n_rows / (write_ms / 1000.0), 0),
        "disk_kb": round(disk_bytes / 1024.0, 2),
        "polars_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "filtered_rows": count_read,
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        results = [benchmark_size(n, Path(td)) for n in (10_000, 50_000, 200_000)]
    Path("data/telemetry_benchmark.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
