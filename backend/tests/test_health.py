from fastapi.testclient import TestClient

from app.main import create_app


def test_health_ok() -> None:
    client = TestClient(create_app())
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["device"] in {"cuda", "mps", "cpu"}
    assert body["version"]
    # Faz 0.4: eksik bileşen (FLAME, YOLO-pose…) model üretilmeden görünür
    keys = {"pipeline", "flame", "mediapipe", "ultralytics", "yolo_pose", "yolo_seg"}
    assert set(body["components"]) == keys
    assert all(set(c) == {"ok", "detail"} for c in body["components"].values())
