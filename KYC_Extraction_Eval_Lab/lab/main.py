"""REST API and review page: uvicorn lab.main:app"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .extract import extract
from .store import Store

ROOT = Path(__file__).resolve().parents[1]


class Document(BaseModel):
    text: str = Field(min_length=10, max_length=200)


class Fields(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    born: str
    country: str
    id: str
    expires: str


class Answer(BaseModel):
    fields: Fields
    reviewer: str = Field(min_length=1, max_length=60)


def create_app(model=None, floor: float | None = None, db: str = "lab.db") -> FastAPI:
    @asynccontextmanager
    async def life(app: FastAPI):
        app.state.store = Store(db)
        if model is None:
            from .train import load
            app.state.model = load(adapter=True)
            app.state.floor = json.loads((ROOT / "results/evals.json").read_text())["confidence_floor"]
        else:
            app.state.model, app.state.floor = model, floor or 0.0
        yield

    app = FastAPI(title="KYC Extraction Eval Lab", lifespan=life)

    @app.get("/")
    def page():
        return FileResponse(ROOT / "web/index.html")

    @app.post("/api/extract")
    def run(d: Document, r: Request):
        got = extract(r.app.state.model, [d.text], r.app.state.floor)[0]
        got["review_id"] = r.app.state.store.ask(d.text, got["fields"], got["reasons"]) if got["reasons"] else None
        return got

    @app.get("/api/reviews")
    def reviews(r: Request):
        rows = r.app.state.store.rows("SELECT * FROM reviews WHERE final IS NULL ORDER BY id LIMIT 50")
        return [{**x, "proposed": json.loads(x["proposed"]), "reasons": json.loads(x["reasons"])} for x in rows]

    @app.post("/api/reviews/{review_id}")
    def answer(review_id: int, a: Answer, r: Request):
        if not r.app.state.store.answer(review_id, a.fields.model_dump(), a.reviewer):
            raise HTTPException(409, "already reviewed or not found")
        return {"ok": True}

    return app


app = create_app()
