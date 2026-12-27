import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import app

CONTROL = json.loads(Path("artifacts/1/control_example.json").read_text())
URL = "/v2/models/wine/infer"
ROW = [13.2, 1.78, 2.14, 11.2, 100.0, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050.0]
ROW2 = [12.37, 0.94, 1.36, 10.6, 88.0, 1.98, 0.57, 0.28, 0.42, 1.95, 1.05, 1.82, 520.0]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def make_request(data, shape=None, name="input", datatype="FP32"):
    if shape is None:
        shape = [len(data) // 13, 13]
    return {"inputs": [{"name": name, "shape": shape, "datatype": datatype, "data": data}]}


def test_health(client):
    assert client.get("/v2/health/live").json() == {"live": True}
    assert client.get("/v2/health/ready").json() == {"ready": True}
    assert client.get("/v2/models/wine/ready").json() == {"name": "wine", "ready": True}


def test_server_metadata(client):
    r = client.get("/v2")
    assert r.status_code == 200
    assert r.json()["name"] == "wine-oip-service"


def test_model_metadata(client):
    r = client.get("/v2/models/wine")
    assert r.status_code == 200
    body = r.json()
    assert body["inputs"] == [{"name": "input", "datatype": "FP32", "shape": [-1, 13]}]
    assert {o["name"] for o in body["outputs"]} == {"probabilities", "label"}


def test_control_example_matches_offline(client):
    r = client.post(URL, json=CONTROL["request"])
    assert r.status_code == 200
    outputs = {o["name"]: o for o in r.json()["outputs"]}
    assert outputs["probabilities"]["shape"] == [3, 3]
    assert outputs["probabilities"]["data"] == pytest.approx(CONTROL["expected_probabilities"], abs=1e-6)
    assert outputs["label"]["data"] == CONTROL["expected_labels"]


def test_nested_data_and_version(client):
    req = make_request([ROW, ROW2], shape=[2, 13])
    r = client.post("/v2/models/wine/versions/1/infer", json=req)
    assert r.status_code == 200
    assert r.json()["model_version"] == "1"


def test_requested_output_and_id(client):
    req = make_request(ROW)
    req["id"] = "abc"
    req["outputs"] = [{"name": "label"}]
    r = client.post(URL, json=req)
    assert r.status_code == 200
    assert r.json()["id"] == "abc"
    assert [o["name"] for o in r.json()["outputs"]] == ["label"]


def test_huge_values_still_ok(client):
    r = client.post(URL, json=make_request([3e38, -3e38, 1e30, 0] + ROW[4:]))
    assert r.status_code == 200


@pytest.mark.parametrize("req", [
    make_request(ROW[:12]),
    make_request(ROW, shape=[1, 14]),
    make_request(ROW, shape=[13]),
    make_request([], shape=[0, 13]),
    make_request(ROW, shape=[-1, 13]),
    make_request(ROW, shape=[100000, 13]),
    make_request(ROW, name="x"),
    make_request(ROW, datatype="INT64"),
    make_request(["a"] + ROW[1:]),
    make_request([True] + ROW[1:]),
    make_request([None] + ROW[1:]),
    make_request([1e39] + ROW[1:]),
    make_request([ROW[:6], ROW[6:12] + [[ROW[12]]]], shape=[1, 13]),
    {"inputs": []},
    {"inputs": [{"name": "input"}]},
    {"inputs": "text"},
    {"something": 1},
    [],
    {"inputs": [{"name": "input", "shape": [1, 13], "datatype": "FP32", "data": ROW, "extra": 1}]},
    {"inputs": [{"name": "input", "shape": [1.0, 13], "datatype": "FP32", "data": ROW}]},
])
def test_bad_requests_give_400(client, req):
    r = client.post(URL, json=req)
    assert r.status_code == 400
    assert "error" in r.json()


def test_bad_json(client):
    r = client.post(URL, content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert "error" in r.json()


def test_nan_in_raw_json(client):
    body = b'{"inputs":[{"name":"input","shape":[1,13],"datatype":"FP32","data":[NaN,1,2,3,4,5,6,7,8,9,10,11,12]}]}'
    r = client.post(URL, content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_deep_nesting(client):
    body = b'{"inputs":' + b"[" * 50000 + b"]" * 50000 + b"}"
    r = client.post(URL, content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_too_large_body(client):
    body = b'{"inputs":[' + b" " * (2 * 1024 * 1024) + b"]}"
    r = client.post(URL, content=body, headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_unknown_model_and_route(client):
    assert client.post("/v2/models/other/infer", json=make_request(ROW)).status_code == 404
    assert client.get("/v2/models/wine/versions/2").status_code == 404
    r = client.get("/nothing")
    assert r.status_code == 404
    assert "error" in r.json()
    assert client.get(URL).status_code == 405


def test_model_name_from_env(monkeypatch):
    monkeypatch.setenv("MODEL_NAME", "wine-renamed")
    with TestClient(app) as c:
        body = c.get("/v2/models/wine-renamed").json()
        assert body["name"] == "wine-renamed"
        assert body["versions"] == ["1"]
        assert c.get("/v2/models/wine").status_code == 404
        r = c.post("/v2/models/wine-renamed/versions/1/infer", json=make_request(ROW))
        assert r.status_code == 200


@pytest.mark.skipif(not Path("artifacts/2/metadata.json").exists(), reason="model version 2 is not trained")
def test_model_version_2(monkeypatch):
    control = json.loads(Path("artifacts/2/control_example.json").read_text())
    monkeypatch.setenv("MODEL_VERSION", "2")
    with TestClient(app) as c:
        assert c.get("/v2/models/wine").json()["versions"] == ["2"]
        assert c.get("/v2/models/wine/versions/1").status_code == 404
        r = c.post("/v2/models/wine/versions/2/infer", json=control["request"])
        out = {o["name"]: o for o in r.json()["outputs"]}
        assert out["label"]["data"] == control["expected_labels"]
        assert out["probabilities"]["data"] == pytest.approx(control["expected_probabilities"], abs=1e-6)


def test_unknown_model_version_fails_startup(monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "7")
    with pytest.raises(RuntimeError):
        with TestClient(app):
            pass


def test_missing_model_path_fails_startup(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    with pytest.raises(RuntimeError):
        with TestClient(app):
            pass
