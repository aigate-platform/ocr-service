import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram

from .contract import Access, Failure, decode, read_input
from .engine import load_model

READY = Gauge("ocr_ready", "Model loaded")
CALLS = Counter("ocr_calls", "O01 responses", ["status"])
SECONDS = (0.1, 0.5, 1, 2, 5, 10, 30, 60)
DURATION = Histogram("ocr_call_seconds", "O01 wall time", buckets=SECONDS)
INFERENCE = Histogram("ocr_inference_seconds", "Engine time", buckets=SECONDS)


def process(model, data, page):
    with decode(data) as image:
        start = perf_counter()
        with INFERENCE.time():
            result = model(image, page)
        return result, perf_counter() - start


def create_app(access: Access, timeout: float = 60, loader=load_model) -> FastAPI:
    if not 0 < timeout <= 60:
        raise ValueError("Invalid OCR timeout")
    executor = ThreadPoolExecutor(max_workers=1)
    model = None
    uploading = False
    work = None

    @asynccontextmanager
    async def lifespan(app):
        nonlocal model
        with executor:
            model = await asyncio.get_running_loop().run_in_executor(executor, loader)
            READY.set(1)
            try:
                yield
            finally:
                READY.set(0)
                model = None

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/ready")
    async def ready():
        return JSONResponse({"ready": model is not None}, status_code=200 if model else 503)

    def completed(future):
        nonlocal work
        work = None
        # A timed-out caller may no longer be waiting for this result.
        if not future.cancelled():
            future.exception()

    async def run(request):
        nonlocal uploading, work
        if model is None:
            raise Failure(503, "unavailable", "Model not ready")
        if uploading or work is not None:
            raise Failure(429, "busy", "OCR is busy")
        uploading = True
        try:
            data, page = await read_input(request)
        finally:
            uploading = False
        work = asyncio.get_running_loop().run_in_executor(executor, process, model, data, page)
        # Cancellation of the HTTP request cannot interrupt native inference.
        work.add_done_callback(completed)
        result, seconds = await asyncio.shield(work)
        return JSONResponse(result, headers={"Server-Timing": f"ocr;dur={seconds * 1000:.3f}"})

    @app.post("/internal/v1/ocr/recognize")
    async def recognize(request: Request):
        trace = request.headers.get("x-trace-id", "").strip()
        start = perf_counter()
        try:
            access.check(request.headers.get("authorization", ""))
            if not trace:
                raise Failure(400, "invalid_request", "X-Trace-Id required")
            async with asyncio.timeout(timeout):
                response = await run(request)
        except Failure as exc:
            response = error(exc, trace)
        except TimeoutError:
            response = error(Failure(504, "timeout", "OCR deadline exceeded"), trace)
        except Exception as exc:
            logging.error("OCR failed (%s)", type(exc).__name__)
            response = error(Failure(503, "unavailable", "OCR unavailable"), trace)
        CALLS.labels(str(response.status_code)).inc()
        DURATION.observe(perf_counter() - start)
        return response

    return app


def error(exc: Failure, trace: str):
    return JSONResponse(
        {"code": exc.code, "message": str(exc), "trace_id": trace or uuid4().hex},
        status_code=exc.status,
        headers={"WWW-Authenticate": "Bearer"} if exc.status == 401 else None,
    )
