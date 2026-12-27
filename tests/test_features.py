import socketserver
import threading

import pytest
from fastapi.testclient import TestClient

from app import app
from features import FeatureStoreError, RedisFeatureStore, parse_row

PASSWORD = "test-password"
CLASS_0 = "14.23,1.71,2.43,15.6,127.0,2.8,3.06,0.28,2.29,5.64,1.04,3.92,1065.0"
CLASS_2 = "12.86,1.35,2.32,18.0,122.0,1.51,1.25,0.21,0.94,4.1,0.76,1.29,630.0"
DATA = {}


def read_command(rfile):
    line = rfile.readline()
    if not line:
        return None
    count = int(line[1:])
    args = []
    for _ in range(count):
        size = int(rfile.readline()[1:])
        args.append(rfile.read(size + 2)[:-2].decode())
    return args


class FakeRedis(socketserver.StreamRequestHandler):
    def handle(self):
        authed = False
        while True:
            args = read_command(self.rfile)
            if args is None:
                return
            if args[0] == "AUTH":
                authed = args[1] == PASSWORD
                self.wfile.write(b"+OK\r\n" if authed else b"-WRONGPASS invalid password\r\n")
            elif not authed:
                self.wfile.write(b"-NOAUTH Authentication required.\r\n")
            elif args[0] == "MGET":
                out = [f"*{len(args) - 1}\r\n".encode()]
                for key in args[1:]:
                    value = DATA.get(key)
                    if value is None:
                        out.append(b"$-1\r\n")
                    else:
                        out.append(f"${len(value)}\r\n{value}\r\n".encode())
                self.wfile.write(b"".join(out))


@pytest.fixture(scope="module")
def redis_port():
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeRedis)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()


@pytest.fixture
def client(redis_port, monkeypatch):
    DATA.clear()
    DATA["wine:42"] = CLASS_0
    monkeypatch.setenv("REDIS_HOST", "127.0.0.1")
    monkeypatch.setenv("REDIS_PORT", str(redis_port))
    monkeypatch.setenv("REDIS_PASSWORD", PASSWORD)
    with TestClient(app) as c:
        yield c


def id_request(ids):
    return {"inputs": [{"name": "wine_id", "shape": [len(ids)], "datatype": "BYTES", "data": ids}]}


def label(response):
    return {o["name"]: o for o in response.json()["outputs"]}["label"]["data"]


def test_metadata_keeps_model_signature(client):
    inputs = client.get("/v2/models/wine").json()["inputs"]
    assert inputs == [{"name": "input", "datatype": "FP32", "shape": [-1, 13]}]


def test_answer_follows_feature_store(client):
    r = client.post("/v2/models/wine/infer", json=id_request(["42"]))
    assert r.status_code == 200
    assert label(r) == [0]

    DATA["wine:42"] = CLASS_2
    r = client.post("/v2/models/wine/infer", json=id_request(["42"]))
    assert label(r) == [2]


def test_unknown_id_is_404(client):
    r = client.post("/v2/models/wine/infer", json=id_request(["42", "nope"]))
    assert r.status_code == 404


@pytest.mark.parametrize("ids", [[""], ["a b"], ["x" * 65], [5]])
def test_bad_ids_are_400(client, ids):
    assert client.post("/v2/models/wine/infer", json=id_request(ids)).status_code == 400


def test_wrong_password_is_503(client, monkeypatch):
    monkeypatch.setattr(app.state.features, "password", "wrong")
    assert client.post("/v2/models/wine/infer", json=id_request(["42"])).status_code == 503


def test_store_down_is_503(client, monkeypatch):
    monkeypatch.setattr(app.state.features, "port", 1)
    assert client.post("/v2/models/wine/infer", json=id_request(["42"])).status_code == 503


def test_id_input_disabled_without_store():
    with TestClient(app) as c:
        assert c.post("/v2/models/wine/infer", json=id_request(["42"])).status_code == 400


def test_parse_row():
    assert len(parse_row(CLASS_0)) == 13
    for bad in ["1,2,3", CLASS_0.replace("14.23", "abc"), CLASS_0.replace("14.23", "nan"), CLASS_0.replace("14.23", "1e39")]:
        with pytest.raises(FeatureStoreError):
            parse_row(bad)


def test_store_unreachable():
    store = RedisFeatureStore("127.0.0.1", 1, None, "wine:", timeout=0.5)
    with pytest.raises(FeatureStoreError):
        store.get_rows(["1"])
