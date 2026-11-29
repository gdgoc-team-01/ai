import logging
from asyncio import sleep
from contextlib import asynccontextmanager
from threading import Thread

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .config import Settings
from .embeddings import Encoder
from .gemini import Gemini
from .masking import Masker
from .routes import router


logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = Settings()
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            app.state.encoder = Encoder()
            break
        except Exception:
            if attempt == max_attempts:
                logger.exception("SigLIP2 initialization failed (%d/%d), aborting startup", attempt, max_attempts)
                raise
            logger.warning("SigLIP2 initialization failed (%d/%d), retrying in 2 seconds", attempt, max_attempts)
            await sleep(2)
    app.state.gemini = Gemini(app.state.settings)
    app.state.masker = Masker(threads=app.state.settings.mask_threads)
    if app.state.settings.mask_preload:  # 첫 마스킹 요청이 모델 로딩까지 기다리지 않도록 미리 불러옴 (실패해도 첫 요청 때 다시 시도)
        Thread(target=preload_masker, args=(app.state.masker,), daemon=True).start()
    try:
        yield
    finally:
        app.state.gemini.close()
        app.state.encoder = None


def preload_masker(masker: Masker):
    try:
        masker.load()
    except Exception:
        logger.exception("Masking model preload failed, will retry on first request")


app = FastAPI(title="GDGoC 분실물 매칭 AI", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(psycopg.OperationalError)
async def database_unavailable(request: Request, exc: Exception):
    logger.error("PostgreSQL unavailable (%s)", type(exc).__name__)
    return JSONResponse(status_code=503, content={"detail": "AI service temporarily unavailable"})


@app.exception_handler(Exception)
async def processing_error(request: Request, exc: Exception):
    logger.exception("Request failed at %s", request.url.path)
    if request.url.path.startswith("/ai/embed/"):
        detail = "Embedding generation failed"
    elif request.url.path == "/ai/mask":
        detail = "Masking failed"
    else:
        detail = "Matching failed"
    return JSONResponse(status_code=500, content={"detail": detail})

