import json
import random
import sys

import requests

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "wine"
N_CASES = int(sys.argv[3]) if len(sys.argv) > 3 else 2000

DATATYPES = ["BOOL", "UINT8", "INT8", "INT32", "INT64", "FP16", "FP32", "FP64", "BYTES", "", "fp32", None, 1]
WEIRD_VALUES = [0, -1, 1.5, 1e38, -1e38, 3.5e38, 1e308, "1", "", None, True, False, [], {}, [1, 2], "NaN"]


def random_value():
    r = random.random()
    if r < 0.6:
        return random.uniform(-10, 10)
    if r < 0.8:
        return random.choice(WEIRD_VALUES)
    return random.randint(-(2 ** 63), 2 ** 63)


def random_shape(sig_shape):
    r = random.random()
    if r < 0.4:
        return [random.randint(1, 8) if d == -1 else d for d in sig_shape]
    if r < 0.6:
        return [random.randint(-2, 3) for _ in range(random.randint(0, 4))]
    if r < 0.7:
        return [random.choice([0, -1, 10 ** 9, 2 ** 63, 1.5, "4", None]), sig_shape[-1]]
    if r < 0.8:
        return "shape"
    return [random.randint(1, 8) if d == -1 else d for d in sig_shape]


def make_case(sig):
    shape = random_shape(sig["shape"])
    if isinstance(shape, list) and all(isinstance(d, int) and 0 <= d <= 128 for d in shape):
        size = 1
        for d in shape:
            size *= d
    else:
        size = random.randint(0, 16)
    if random.random() < 0.3:
        size += random.choice([-1, 1, 5])
    data = [random_value() for _ in range(max(size, 0))]
    if random.random() < 0.1:
        data = [data]
    inp = {
        "name": sig["name"] if random.random() < 0.85 else random.choice(["x", "", None, 5]),
        "shape": shape,
        "datatype": sig["datatype"] if random.random() < 0.85 else random.choice(DATATYPES),
        "data": data if random.random() < 0.95 else random.choice(["data", None, 1, {}]),
    }
    if random.random() < 0.1:
        inp.pop(random.choice(list(inp)))
    if random.random() < 0.05:
        inp["junk"] = 1
    body = {"inputs": [inp] * random.choice([1, 1, 1, 0, 2])}
    if random.random() < 0.05:
        body = random.choice([[], "str", 1, None, {"inputs": None}])
    return body


def main():
    random.seed(0)
    with requests.Session() as client:
        meta = client.get(f"{BASE_URL}/v2/models/{MODEL}", timeout=10).json()
        sig = meta["inputs"][0]
        print("signature:", sig)
        stats = {}
        bad = 0
        for _ in range(N_CASES):
            body = make_case(sig)
            r = client.post(f"{BASE_URL}/v2/models/{MODEL}/infer", data=json.dumps(body), headers={"content-type": "application/json"}, timeout=10)
            stats[r.status_code] = stats.get(r.status_code, 0) + 1
            try:
                payload = r.json()
            except ValueError:
                payload = None
            ok_body = isinstance(payload, dict) and ("outputs" in payload if r.status_code == 200 else "error" in payload)
            if r.status_code >= 500 or not ok_body:
                bad += 1
                print("FAIL", r.status_code, json.dumps(body)[:200], r.text[:200])
        print("status codes:", dict(sorted(stats.items())))
        print("failures:", bad)
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
