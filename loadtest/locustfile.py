import random

from locust import HttpUser, between, task

FEATURE_RANGES = [
    (11.03, 14.83),
    (0.74, 5.8),
    (1.36, 3.23),
    (10.6, 30.0),
    (70.0, 162.0),
    (0.98, 3.88),
    (0.34, 5.08),
    (0.13, 0.66),
    (0.41, 3.58),
    (1.28, 13.0),
    (0.48, 1.71),
    (1.27, 4.0),
    (278.0, 1680.0),
]


def make_body(batch):
    data = []
    for _ in range(batch):
        for low, high in FEATURE_RANGES:
            data.append(round(random.uniform(low, high), 2))
    return {"inputs": [{"name": "input", "shape": [batch, 13], "datatype": "FP32", "data": data}]}


class InferUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task(10)
    def infer_one(self):
        self.client.post("/v2/models/wine/infer", json=make_body(1), name="infer batch=1")

    @task(2)
    def infer_batch(self):
        self.client.post("/v2/models/wine/infer", json=make_body(32), name="infer batch=32")

    @task(1)
    def ready(self):
        self.client.get("/v2/health/ready", name="ready")
