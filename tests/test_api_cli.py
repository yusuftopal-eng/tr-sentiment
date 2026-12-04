import json

from fastapi.testclient import TestClient

from trsent.api import app
from trsent.cli import main

client = TestClient(app)


def test_predict_endpoint():
    r = client.post("/predict", json={"text": "Hiç beğenmedim"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "negative"
    assert [t["token"] for t in body["tokens"]] == ["hic", "begenmedim"]


def test_batch_and_validation():
    r = client.post("/predict/batch", json={"texts": ["harika", "berbat"]})
    assert [p["label"] for p in r.json()] == ["positive", "negative"]
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422


def test_health_and_static_demo():
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/model.json").json()["format"] == "trsent-linear/1"
    assert "trsent" in client.get("/").text


def test_cli_predict_json(capsys):
    assert main(["predict", "--json", "çok iyi", "iyi değil"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["label"] for line in lines] == ["positive", "negative"]


def test_cli_predict_explain(capsys):
    main(["predict", "--explain", "berbat"])
    out = capsys.readouterr().out
    assert out.startswith("- negative") and "berbat" in out


def test_cli_reports_a_missing_model_without_a_traceback(capsys):
    assert main(["predict", "--model", "missing.json", "x"]) == 2
    assert "missing.json" in capsys.readouterr().err
