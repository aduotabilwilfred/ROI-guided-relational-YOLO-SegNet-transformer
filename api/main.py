from contextlib import asynccontextmanager
import logging
from pathlib import Path
import secrets
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from .config import Settings
from .inference import InferenceBusy, InferenceEngine, InvalidImage, ModelUnavailable
from .schemas import AnalysisResult, ModelStatus

logger = logging.getLogger(__name__)


class UploadLimitMiddleware:
    """Bound the request before multipart buffering, including chunked uploads."""

    def __init__(self, app, limit: int):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        try:
            length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            length = 0
        if length > self.limit:
            return await JSONResponse({"detail": "Upload exceeds the configured request size limit."}, status_code=413)(scope, receive, send)
        total = 0

        async def limited_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > self.limit:
                raise HTTPException(413, "Upload exceeds the configured request size limit.")
            return message

        return await self.app(scope, limited_receive, send)


class BearerTokenMiddleware:
    """Optional deployment token; disabled when API_ACCESS_TOKEN is unset."""

    def __init__(self, app, token: str | None):
        self.app = app
        self.token = token

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") == "OPTIONS" or self.token is None:
            return await self.app(scope, receive, send)
        supplied = dict(scope.get("headers", [])).get(b"authorization", b"").decode("latin-1")
        expected = f"Bearer {self.token}"
        if not secrets.compare_digest(supplied, expected):
            return await JSONResponse(
                {"detail": "Authentication required."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
            )(scope, receive, send)
        return await self.app(scope, receive, send)


class AnalyzeRateLimitMiddleware:
    """Small single-process fixed-window guard for the expensive endpoint."""

    def __init__(self, app, requests: int, window_seconds: int):
        self.app = app
        self.requests = requests
        self.window_seconds = window_seconds
        self.clients: dict[str, tuple[float, int]] = {}

    async def __call__(self, scope, receive, send):
        if self.requests == 0 or scope["type"] != "http" or scope.get("method") != "POST" or scope.get("path") != "/analyze":
            return await self.app(scope, receive, send)
        # Uvicorn handles forwarded addresses only from configured trusted proxies.
        client = (scope.get("client") or ("unknown", 0))[0]
        now = time.monotonic()
        started, count = self.clients.get(client, (now, 0))
        if now - started >= self.window_seconds:
            started, count = now, 0
        if count >= self.requests:
            retry = max(1, int(self.window_seconds - (now - started)))
            return await JSONResponse(
                {"detail": "Too many analysis requests. Please retry later."},
                status_code=429,
                headers={"Retry-After": str(retry), "Cache-Control": "no-store"},
            )(scope, receive, send)
        self.clients[client] = (started, count + 1)
        if len(self.clients) > 2048:
            self.clients = {key: value for key, value in self.clients.items() if now - value[0] < self.window_seconds}
        return await self.app(scope, receive, send)


class PrivacyHeadersMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                replaced = {b"cache-control", b"x-content-type-options"}
                headers = [header for header in message.get("headers", []) if header[0].lower() not in replaced]
                headers.extend(((b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff")))
                message["headers"] = headers
            await send(message)

        return await self.app(scope, receive, send_with_headers)


def create_app(settings: Settings | None = None, engine: InferenceEngine | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    engine = engine or InferenceEngine(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await run_in_threadpool(engine.load)
        try:
            yield
        finally:
            if hasattr(engine, "close"):
                await run_in_threadpool(engine.close)

    docs_url = "/docs" if settings.enable_docs else None
    openapi_url = "/openapi.json" if settings.enable_docs else None
    application = FastAPI(title="Bone Tumour Research API", version="1.1.0", lifespan=lifespan, description="Local experimental ROI, relational-mask and binary classification inference. Not for clinical diagnosis.", docs_url=docs_url, redoc_url=None, openapi_url=openapi_url)
    application.add_middleware(UploadLimitMiddleware, limit=settings.max_bytes + 64 * 1024)
    application.add_middleware(AnalyzeRateLimitMiddleware, requests=settings.rate_limit_requests, window_seconds=settings.rate_limit_window_seconds)
    application.add_middleware(BearerTokenMiddleware, token=settings.access_token)
    application.add_middleware(PrivacyHeadersMiddleware)
    application.add_middleware(CORSMiddleware, allow_origins=list(settings.origins), allow_origin_regex=settings.origin_regex, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Authorization"], allow_credentials=False)

    @application.get("/health", response_model=ModelStatus)
    def health():
        return engine.status()

    @application.post("/analyze", response_model=AnalysisResult)
    async def analyze(file: UploadFile = File(...)):
        try:
            if file.content_type not in {"image/jpeg", "image/png"}:
                raise HTTPException(415, "Upload a JPEG or PNG image.")
            payload = bytearray()
            while chunk := await file.read(64 * 1024):
                payload.extend(chunk)
                if len(payload) > settings.max_bytes:
                    raise HTTPException(413, f"Choose an image no larger than {settings.max_bytes / 2**20:g} MiB.")
            filename = Path((file.filename or "xray").replace("\\", "/")).name[:160]
            return await run_in_threadpool(engine.analyze, bytes(payload), filename)
        except HTTPException:
            raise
        except InvalidImage as exc:
            raise HTTPException(422, str(exc)) from None
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc)) from None
        except InferenceBusy as exc:
            raise HTTPException(409, str(exc)) from None
        except Exception:
            logger.exception("Image analysis failed")
            raise HTTPException(500, "Analysis failed. Retry the image or check the server console.") from None
        finally:
            await file.close()

    return application


app = create_app()
