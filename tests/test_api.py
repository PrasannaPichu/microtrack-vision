from pathlib import Path

from fastapi.testclient import TestClient

from microtrack.api.app import create_app


def test_api_health_and_security_guards(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path / "data", weights_dir=tmp_path / "weights")
    with TestClient(app) as client:
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        r_ready = client.get("/api/v1/ready")
        assert r_ready.status_code == 200

        # Invalid binary upload disguised as .mp4 must be rejected by real decode
        r_bad = client.post(
            "/api/v1/videos/upload",
            files={"file": ("evil.mp4", b"not a real video stream", "video/mp4")},
        )
        assert r_bad.status_code == 400

        # Path traversal attempt in source_path must be blocked
        r_trav = client.post(
            "/api/v1/runs",
            json={"source_path": "../../../../etc/passwd"},
        )
        assert r_trav.status_code in (403, 404)

        # Missing run returns 404
        assert client.get("/api/v1/runs/nonexistent").status_code == 404
