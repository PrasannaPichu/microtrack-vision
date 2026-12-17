# MicroTrack Vision — Storage, Deployment & Maintenance Guide

## 1. Current Single-Host Architecture
- **Transactional Metadata**: SQLite (`data/microtrack.db`) in WAL mode with `PRAGMA foreign_keys=ON` and versioned `schema_migrations` (`v1`: batch runs, `v2`: cameras, live sessions, recording segments, live tracks, live events, export jobs, retention settings, audit events).
- **Encoded Media**: Local filesystem (`data/media/{camera_id}/{session_id}/{segment_id}.mp4`) written atomically via `.tmp.mp4` + SHA-256 verification before marking `status='ready'`.
- **Batch Analytical Telemetry**: Apache Arrow / Parquet (`data/runs/{run_id}/telemetry/*.parquet`) queried via Polars.

## 2. Migration Path to Multi-Writer PostgreSQL + Object Storage (S3 / GCS)
1. **Database**: Replace `sqlite3.connect` in `RunMetadataStore` and `LiveReplayStore` with `psycopg` / SQLAlchemy connection pooling against PostgreSQL 15+. Convert `INTEGER PRIMARY KEY AUTOINCREMENT` to `BIGSERIAL PRIMARY KEY`, keep `TEXT` ISO-8601 UTC or migrate to `TIMESTAMPTZ`, and preserve the exact `(camera_id, start_ts_utc, end_ts_utc)` and `(session_id, capture_ts_utc)` B-tree indexes.
2. **Media Storage**: Replace `SegmentRecorder` local `.replace()` with multipart upload to S3/GCS (`storage_key = "{camera_id}/{session_id}/{segment_id}.mp4"`), returning presigned URLs for `stream_segment_video` and `download_replay_export`.

## 3. Maintenance & Operations
- **Backup & Restore**: Stop writes (or use `sqlite3 data/microtrack.db ".backup 'backup.db'"` during WAL mode) and snapshot `data/media/` together so metadata and media keys remain consistent.
- **Storage Growth & Retention**: Configure `max_age_hours` and `max_storage_mb` via `PUT /api/v1/retention` or the Replay UI. `POST /api/v1/retention/cleanup` deletes expired/over-quota segments while automatically protecting any segment overlapping a `pending` or `running` export job.
- **Restart & Crash Recovery**: On startup, `reconcile_on_startup()` marks interrupted `active` sessions as `interrupted`, `writing` segments as `incomplete`, missing media files as `missing`, and deletes orphaned `.tmp.mp4` files.
- **Device Recovery**: Browser camera disconnects, permission denials, and no-device states surface actionable alerts and release `MediaStream` + `WebSocket` + `SegmentRecorder` cleanly on `Stop`.

## Authorized road-camera setup

Run one API process on a host that can reach the operator-provided camera. Register the camera in **Live → Add Approved RTSP Camera** with a camera ID and the credential-free stream address. Match that ID and stream address in the server environment. Put any credentials in the server configuration only. Do not commit the environment file.

```dotenv
MICROTRACK_RTSP_ALLOWLIST=192.168.1.50
MICROTRACK_RTSP_SOURCES='{"road_gate":"rtsp://192.168.1.50:554/stream"}'
```

Use the camera's actual approved address and ID. Restart the API after changing configuration. If using Uvicorn to read the environment file, add `--env-file .env` to its existing start command. Rebuild the frontend with `npm --prefix frontend run build`, then start the API from the project root. Select the road camera in Live, enable recording if authorized, and click Start Live. Click Stop to finalize the last segment. In Replay, choose the same camera and prepare the requested interval. Recording and preview use server-side capture.

SQLite migration 3 adds the recording frame index. New recordings support sequence-based matching and exact capture-time range selection. Older recordings lack the index and remain accessible through their raw segment endpoint. Create a new session for range-accurate export. Exports concatenate available samples at the encoded frame rate. The replay screen lists gaps separately.

The automated road test substitutes the OpenCV capture device. The actual camera transport, browser playback, sustained load, and interrupted network recovery still require testing with the operator's feed. The current road loop performs recording and inference serially and requires a new session after a disconnect. The local application should remain on loopback or behind the operator's authenticated private access layer. Do not expose it directly to the internet.

### Start the road feed automatically

After registering an authorized camera and configuring its URL in `MICROTRACK_RTSP_SOURCES`, set `MICROTRACK_AUTO_CAMERA_ID=road_gate` to the matching registered ID. Set `MICROTRACK_AUTO_RECORD=1` only when ongoing recording is authorized. Restart the API to start the feed. The console opens on Live, attaches to the shared server session and displays the acquisition timestamp of each annotated preview. Opening Replay or Upload leaves this server-owned feed running. Stop ends it for all viewers.

Replay requires enabled recording and saved, finalized segments. Time slots with no stored footage remain unavailable. Automatic startup starts the feed once per API process and does not reconnect automatically after a stream failure.
