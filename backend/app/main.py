import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import models  # noqa: F401
from app.api.v1.router import router as v1_router
from app.api.v1.extractions import router as extractions_router
from app.api.v1.research import router as research_router
from app.api.v1.verifications import router as verifications_router
from app.api.v1.risk_analysis import router as risk_analysis_router
from app.core.config import get_settings
from app.db.base import Base
from app.db.session import engine

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
settings = get_settings()
app = FastAPI(title=settings.app_name, version=settings.app_version)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Authorization"])


@app.on_event("startup")
def initialize_database():
    Base.metadata.create_all(bind=engine)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    messages = [error.get("msg", "Invalid request.") for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": messages})


@app.exception_handler(Exception)
async def unexpected_error_handler(_: Request, exc: Exception):
    logging.getLogger(__name__).error("Unhandled application error: %s", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "An unexpected server error occurred."})


app.include_router(v1_router, prefix="/api/v1")
app.include_router(extractions_router, prefix="/api/v1")
app.include_router(research_router, prefix="/api/v1")
app.include_router(verifications_router, prefix="/api/v1")
app.include_router(risk_analysis_router, prefix="/api/v1")
