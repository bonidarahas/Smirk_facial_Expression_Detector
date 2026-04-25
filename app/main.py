from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Eagerly warm up the model on startup
    try:
        from app.core.model import get_model
        get_model()
        print("Model loaded successfully.")
    except FileNotFoundError as e:
        print(f"[WARNING] {e}")
    yield


app = FastAPI(
    title="Smirk — Facial Expression Detection API",
    description=(
        "Real-time facial expression detection powered by a custom CNN. "
        "Supports single-image, batch, and annotated inference endpoints."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")
