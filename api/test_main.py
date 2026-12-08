from fastapi.testclient import TestClient

from api.main import app


def test_health_and_not_ready() -> None:
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json()["ready"] is False
        assert client.post("/v1/predict", json={"minutes": -1}).status_code == 422
        assert client.post("/v1/predict", json={}).status_code == 503
