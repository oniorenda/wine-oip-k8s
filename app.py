import logging
import math
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from features import FeatureStoreError, RedisFeatureStore
from model import INPUT_DATATYPE, INPUT_NAME, N_FEATURES, OUTPUTS, load_bundle, warmup

ID_INPUT_NAME = "wine_id"
ID_INPUT_DATATYPE = "BYTES"
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_BATCH = int(os.getenv("MAX_BATCH", "1024"))
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(1024 * 1024)))
SLOT_TIMEOUT = float(os.getenv("SLOT_TIMEOUT", "5"))
FLOAT32_MAX = float(np.finfo(np.float32).max)
SERVER_NAME = "wine-oip-service"
SERVER_VERSION = os.getenv("SERVICE_VERSION", "1")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("service")


class TensorMetadata(BaseModel):
    name: str
    datatype: str
    shape: list[int]


class ServerMetadata(BaseModel):
    name: str
    version: str
    extensions: list[str]


class ModelMetadata(BaseModel):
    name: str
    versions: list[str]
    platform: str
    inputs: list[TensorMetadata]
    outputs: list[TensorMetadata]


class LiveResponse(BaseModel):
    live: bool


class ReadyResponse(BaseModel):
    ready: bool


class ModelReadyResponse(BaseModel):
    name: str
    ready: bool


class ErrorResponse(BaseModel):
    error: str


class RequestInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    shape: list[int]
    datatype: str
    parameters: dict[str, Any] | None = None
    data: list[Any]


class RequestOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    parameters: dict[str, Any] | None = None


class InferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str | None = None
    parameters: dict[str, Any] | None = None
    inputs: list[RequestInput] = Field(min_length=1)
    outputs: list[RequestOutput] | None = None


class ResponseOutput(BaseModel):
    name: str
    shape: list[int]
    datatype: str
    data: list[float] | list[int]


class InferenceResponse(BaseModel):
    model_name: str
    model_version: str
    id: str | None = None
    outputs: list[ResponseOutput]


ERRORS = {
    400: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    413: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


def make_feature_store() -> RedisFeatureStore | None:
    host = os.getenv("REDIS_HOST", "")
    if not host:
        return None
    return RedisFeatureStore(
        host=host,
        port=int(os.getenv("REDIS_PORT", "6379")),
        password=os.getenv("REDIS_PASSWORD") or None,
        key_prefix=os.getenv("FEATURE_KEY_PREFIX", "wine:"),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv("MODEL_PATH", "artifacts")
    model_version = os.getenv("MODEL_VERSION", "1")
    app.state.bundle = load_bundle(model_path, model_version, os.getenv("MODEL_NAME") or None)
    warmup(app.state.bundle)
    app.state.predict_slot = threading.Semaphore(1)
    app.state.features = make_feature_store()
    logger.info("model %s v%s loaded from %s", app.state.bundle.name, app.state.bundle.version, model_path)
    if app.state.features is not None:
        logger.info("feature store %s:%s", app.state.features.host, app.state.features.port)
    yield
    app.state.bundle = None


app = FastAPI(title=SERVER_NAME, version=SERVER_VERSION, lifespan=lifespan)


@app.middleware("http")
async def limit_and_log(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    start = time.perf_counter()

    content_length = request.headers.get("content-length")
    if content_length is not None:
        if not content_length.isdigit():
            return JSONResponse({"error": "invalid content-length"}, status_code=400)
        if int(content_length) > MAX_BODY_BYTES:
            return JSONResponse({"error": "request body too large"}, status_code=413)

    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    response.headers["x-request-id"] = request_id
    logger.info(
        "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
        request_id, request.method, request.url.path, response.status_code, duration_ms,
    )
    return response


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code, headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    parts = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(x) for x in err.get("loc", []))
        parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
    return JSONResponse({"error": "; ".join(parts) or "invalid request"}, status_code=400)


@app.exception_handler(Exception)
async def unknown_error_handler(request: Request, exc: Exception):
    logger.exception("unhandled error")
    return JSONResponse({"error": "internal server error"}, status_code=500)


def check_model(name: str, version: str | None = None):
    bundle = app.state.bundle
    if name != bundle.name:
        raise HTTPException(404, f"model '{name}' not found")
    if version is not None and version != bundle.version:
        raise HTTPException(404, f"model '{name}' version '{version}' not found")
    return bundle


def flatten_data(data: list) -> list:
    if all(isinstance(row, list) for row in data) and len(data) > 0:
        flat = []
        for row in data:
            for value in row:
                if isinstance(value, list):
                    raise HTTPException(400, "data must be a flat list or a list of rows")
                flat.append(value)
        return flat
    return data


def parse_input(req: InferenceRequest) -> np.ndarray:
    if len(req.inputs) != 1:
        raise HTTPException(400, f"expected exactly 1 input, got {len(req.inputs)}")
    inp = req.inputs[0]

    if inp.name == ID_INPUT_NAME and app.state.features is not None:
        return load_features(inp)
    if inp.name != INPUT_NAME:
        raise HTTPException(400, f"unexpected input '{inp.name}', expected '{INPUT_NAME}'")
    if inp.datatype != INPUT_DATATYPE:
        raise HTTPException(400, f"unexpected datatype '{inp.datatype}', expected '{INPUT_DATATYPE}'")
    if len(inp.shape) != 2 or inp.shape[1] != N_FEATURES:
        raise HTTPException(400, f"shape must be [batch, {N_FEATURES}], got {inp.shape}")
    batch = inp.shape[0]
    if batch < 1 or batch > MAX_BATCH:
        raise HTTPException(400, f"batch size must be between 1 and {MAX_BATCH}, got {batch}")

    flat = flatten_data(inp.data)
    if len(flat) != batch * N_FEATURES:
        raise HTTPException(400, f"data has {len(flat)} elements, shape {inp.shape} needs {batch * N_FEATURES}")

    for value in flat:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise HTTPException(400, "all data elements must be numbers")
        if not math.isfinite(value) or abs(value) > FLOAT32_MAX:
            raise HTTPException(400, "data elements must be finite FP32 values")

    return np.array(flat, dtype=np.float32).reshape(batch, N_FEATURES)


def load_features(inp: RequestInput) -> np.ndarray:
    if inp.datatype != ID_INPUT_DATATYPE:
        raise HTTPException(400, f"unexpected datatype '{inp.datatype}', expected '{ID_INPUT_DATATYPE}'")
    if len(inp.shape) != 1:
        raise HTTPException(400, f"shape must be [batch], got {inp.shape}")
    batch = inp.shape[0]
    if batch < 1 or batch > MAX_BATCH:
        raise HTTPException(400, f"batch size must be between 1 and {MAX_BATCH}, got {batch}")
    if len(inp.data) != batch:
        raise HTTPException(400, f"data has {len(inp.data)} elements, shape {inp.shape} needs {batch}")
    for value in inp.data:
        if not isinstance(value, str) or not ID_PATTERN.match(value):
            raise HTTPException(400, "wine_id must be a string of letters, digits, '_' or '-' up to 64 chars")

    try:
        rows = app.state.features.get_rows(inp.data)
    except FeatureStoreError as e:
        logger.warning("feature store error: %s", e)
        raise HTTPException(503, "feature store unavailable")

    for wine_id, row in zip(inp.data, rows):
        if row is None:
            raise HTTPException(404, f"wine_id '{wine_id}' not found in feature store")
    return np.array(rows, dtype=np.float32).reshape(batch, N_FEATURES)


def requested_outputs(req: InferenceRequest) -> list[str]:
    if not req.outputs:
        return list(OUTPUTS)
    names = []
    for out in req.outputs:
        if out.name not in OUTPUTS:
            raise HTTPException(400, f"unknown output '{out.name}'")
        if out.name not in names:
            names.append(out.name)
    return names


def run_inference(name: str, version: str | None, req: InferenceRequest) -> InferenceResponse:
    bundle = check_model(name, version)
    x = parse_input(req)
    out_names = requested_outputs(req)

    slot = app.state.predict_slot
    if not slot.acquire(timeout=SLOT_TIMEOUT):
        raise HTTPException(503, "inference capacity exhausted")
    try:
        result = bundle.predict(x)
    finally:
        slot.release()

    if not np.isfinite(result["probabilities"]).all():
        raise HTTPException(500, "model returned non-finite values")

    outputs = []
    for out_name in out_names:
        arr = result[out_name]
        outputs.append(ResponseOutput(
            name=out_name,
            shape=list(arr.shape),
            datatype=OUTPUTS[out_name]["datatype"],
            data=arr.flatten().tolist(),
        ))
    return InferenceResponse(model_name=bundle.name, model_version=bundle.version, id=req.id, outputs=outputs)


@app.get("/v2", response_model=ServerMetadata)
def server_metadata():
    return ServerMetadata(name=SERVER_NAME, version=SERVER_VERSION, extensions=[])


@app.get("/v2/health/live", response_model=LiveResponse)
def health_live():
    return LiveResponse(live=True)


@app.get("/v2/health/ready", response_model=ReadyResponse)
def health_ready():
    return ReadyResponse(ready=app.state.bundle is not None)


def make_model_metadata(bundle) -> ModelMetadata:
    return ModelMetadata(
        name=bundle.name,
        versions=[bundle.version],
        platform="onnx",
        inputs=[TensorMetadata(name=INPUT_NAME, datatype=INPUT_DATATYPE, shape=[-1, N_FEATURES])],
        outputs=[TensorMetadata(name=k, datatype=v["datatype"], shape=v["shape"]) for k, v in OUTPUTS.items()],
    )


@app.get("/v2/models/{model_name}", response_model=ModelMetadata, responses=ERRORS)
def model_metadata(model_name: str):
    return make_model_metadata(check_model(model_name))


@app.get("/v2/models/{model_name}/versions/{model_version}", response_model=ModelMetadata, responses=ERRORS)
def model_version_metadata(model_name: str, model_version: str):
    return make_model_metadata(check_model(model_name, model_version))


@app.get("/v2/models/{model_name}/ready", response_model=ModelReadyResponse, responses=ERRORS)
def model_ready(model_name: str):
    bundle = check_model(model_name)
    return ModelReadyResponse(name=bundle.name, ready=True)


@app.get("/v2/models/{model_name}/versions/{model_version}/ready", response_model=ModelReadyResponse, responses=ERRORS)
def model_version_ready(model_name: str, model_version: str):
    bundle = check_model(model_name, model_version)
    return ModelReadyResponse(name=bundle.name, ready=True)


@app.post("/v2/models/{model_name}/infer", response_model=InferenceResponse, response_model_exclude_none=True, responses=ERRORS)
def infer(model_name: str, request: InferenceRequest):
    return run_inference(model_name, None, request)


@app.post("/v2/models/{model_name}/versions/{model_version}/infer", response_model=InferenceResponse, response_model_exclude_none=True, responses=ERRORS)
def infer_version(model_name: str, model_version: str, request: InferenceRequest):
    return run_inference(model_name, model_version, request)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
