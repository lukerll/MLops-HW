import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal, Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.model import Model
from app.features import feature_gain

MAX_BODY = 64 * 1024


def reject_constant(value):
    raise ValueError(f"Non-standard JSON constant: {value}")


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > MAX_BODY:
                return await JSONResponse({"error": "Request body exceeds 64 KiB"}, 413)(scope, receive, send)
            if not message.get("more_body", False):
                break
        if scope["method"] == "POST" and scope["path"].endswith("/infer"):
            try:
                parsed = json.loads(body, parse_constant=reject_constant)
                def check_unicode(value):
                    if isinstance(value, str):
                        value.encode("utf-8", errors="strict")
                    elif isinstance(value, list):
                        for item in value:
                            check_unicode(item)
                    elif isinstance(value, dict):
                        for key, item in value.items():
                            check_unicode(key)
                            check_unicode(item)
                check_unicode(parsed)
            except (ValueError, UnicodeError, RecursionError):
                return await JSONResponse({"error": "Invalid JSON body"}, 400)(scope, receive, send)
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()
        await self.app(scope, replay, send)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    parameters: dict[str, bool | int | str] = Field(default_factory=dict)


class Input(StrictModel):
    name: str
    datatype: Literal["FP32"]
    shape: list[Annotated[int, Field(strict=True, gt=0)]] = Field(min_length=4, max_length=4)
    data: list[Any]

    @field_validator("data")
    @classmethod
    def validate_tensor(cls, data):
        def visit(value, shape):
            if not isinstance(value, list) or len(value) != shape[0]:
                raise ValueError("Data must be flat [784] or nested [1,1,28,28]")
            if len(shape) > 1:
                return [number for row in value for number in visit(row, shape[1:])]
            for number in value:
                if type(number) not in (int, float):
                    raise ValueError("FP32 data must contain numbers, excluding booleans")
                if not -float(np.finfo(np.float32).max) <= number <= float(np.finfo(np.float32).max):
                    raise ValueError("Data must contain finite FP32 numbers")
            return value
        return visit(data, [784] if len(data) == 784 else [1, 1, 28, 28])


class Output(StrictModel):
    name: str


class InferRequest(StrictModel):
    id: str | None = None
    inputs: list[Input] = Field(min_length=1, max_length=1)
    outputs: list[Output] | None = Field(default=None, min_length=1, max_length=1)


def create_app(model_path: Path | None = None):
    model_name = os.getenv("MODEL_NAME", "mnist")
    configured_version = os.getenv("MODEL_VERSION", "1")
    server_version = os.getenv("SERVER_VERSION", "1.0.0")

    @asynccontextmanager
    async def lifespan(app):
        path = model_path or Path(os.getenv("MODEL_PATH", Path(__file__).resolve().parents[1] / "model/mnist-1.onnx"))
        app.state.model = Model(path)
        yield
        app.state.model = None

    app = FastAPI(title="MNIST Open Inference Protocol V2", version=server_version, lifespan=lifespan)
    app.state.model = None
    app.add_middleware(BodyLimit)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse({"error": "Invalid request: " + "; ".join(
            f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in exc.errors())}, 400)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request, exc):
        return JSONResponse({"error": str(exc.detail)}, exc.status_code)

    @app.exception_handler(Exception)
    async def internal_error(request, exc):
        logging.getLogger(__name__).error("Inference service error", exc_info=exc)
        return JSONResponse({"error": "Internal server error"}, 500)

    def get_model(name=None, version=None):
        if (name is not None and name != model_name) or version not in (None, configured_version):
            raise HTTPException(404, "Model or version not found")
        if app.state.model is None:
            raise HTTPException(503, "Model is not ready")
        return app.state.model

    @app.get("/v2")
    def server_metadata():
        return {"name": "mnist-server", "version": server_version, "extensions": []}

    @app.get("/v2/health/live")
    def live():
        return {"live": True}

    @app.get("/v2/health/ready")
    def ready():
        get_model()
        return {"ready": True}

    @app.get("/v2/models/{model_name}/ready")
    @app.get("/v2/models/{model_name}/versions/{model_version}/ready")
    def model_ready(model_name: str, model_version: str | None = None):
        get_model(model_name, model_version)
        return {"name": model_name, "ready": True}

    @app.get("/v2/models/{model_name}")
    @app.get("/v2/models/{model_name}/versions/{model_version}")
    def metadata(model_name: str, model_version: str | None = None):
        model = get_model(model_name, model_version)
        return {"name": model_name, "versions": [configured_version], "platform": "onnx_onnxv1",
                "inputs": model.inputs, "outputs": model.outputs}

    @app.post("/v2/models/{model_name}/infer")
    @app.post("/v2/models/{model_name}/versions/{model_version}/infer")
    def infer(payload: InferRequest, model_name: str, model_version: str | None = None):
        model = get_model(model_name, model_version)
        tensor = payload.inputs[0]
        expected = model.inputs[0]
        if tensor.name != expected["name"] or tensor.shape != expected["shape"]:
            raise HTTPException(400, "Invalid input name or shape; see model metadata")
        if payload.parameters not in ({}, {"feature_key": "mnist:gain"}) or tensor.parameters or any(x.parameters for x in payload.outputs or []):
            raise HTTPException(400, "No optional parameters are supported")
        if payload.outputs and payload.outputs[0].name != model.outputs[0]["name"]:
            raise HTTPException(400, "Unknown output name")
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(tensor.data, dtype=np.float32).reshape(tensor.shape)
        if not np.isfinite(values).all():
            raise HTTPException(400, "Data must contain finite FP32 numbers")
        if payload.parameters:
            try:
                gain = feature_gain()
            except (OSError, ValueError, RuntimeError) as exc:
                raise HTTPException(503, "Feature database unavailable") from exc
            with np.errstate(over="ignore", invalid="ignore"):
                values = values * np.float32(gain)
            if not np.isfinite(values).all():
                raise HTTPException(400, "Feature produced non-finite input")
        try:
            results = model.predict(values)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        response = {"model_name": model_name, "model_version": configured_version, "outputs": [
            {**meta, "shape": list(value.shape), "data": value.flatten().tolist()}
            for meta, value in zip(model.outputs, results)]}
        if payload.id is not None:
            response["id"] = payload.id
        return response

    return app


app = create_app()
