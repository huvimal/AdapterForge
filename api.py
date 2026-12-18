"""Serve an adapter: ADAPTER=adapters/n8000 uvicorn api:app --host 127.0.0.1 --port 8517"""
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from adapterforge import __version__
from adapterforge.predict import Extractor


class Request(BaseModel):
    text: str = Field(min_length=1, max_length=300, pattern=r"\S")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.extractor, app.state.lock = Extractor(os.environ["ADAPTER"]), threading.Lock()
    yield


app = FastAPI(title="AdapterForge", version=__version__, lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract")
def extract(body: Request):
    """The result lists slot values that are not in the request, because those were made up."""
    if not app.state.lock.acquire(timeout=20):
        raise HTTPException(503, "Busy, try again")
    try:
        result = app.state.extractor(body.text)
    finally:
        app.state.lock.release()
    if result is None:
        raise HTTPException(502, "The model did not return valid JSON")
    return result
