"""M16: thin FastAPI layer — routes only parse input and call services/core.

Automatic OpenAPI docs at /docs; ui/static served offline via StaticFiles.
Run: uvicorn api.app:app
"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from api import services
from api.services import ApiError, AppState


class SearchPayload(BaseModel):
    query: str = ""
    k: int = 10
    method: str = "bm25"
    mode: str = "no_llm"
    as_of: Optional[str] = None
    expansion: str = "bfs"
    inference: str = "forward"


class ComparePayload(BaseModel):
    query: str = ""
    k: int = 10
    method: str = "bm25"
    as_of: Optional[str] = None


class NewClausePayload(BaseModel):
    number: str = "1"
    clause_type: str = "بند"
    text: str = ""
    parent_number: Optional[str] = None


class NewDocumentPayload(BaseModel):
    doc_id: Optional[str] = None
    title: str = ""
    date: str = ""
    topic: str = "عمومی"
    clauses: list[NewClausePayload] = []
    mode: str = "regex_nb"


def create_app(dataset: str = "small") -> FastAPI:
    state = AppState(dataset)
    app = FastAPI(
        title="موتور جستجوی بخشنامه با تشخیص اعتبار",
        description="رابط نازک FastAPI روی هسته دست‌نویس (گراف، استنتاج، بازیابی).",
        version=config.DATASET_VERSION,
    )
    app.state.core = state

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status_code,
                            content={"error_fa": exc.message_fa})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        message = first.get("msg", "ورودی نامعتبر است")
        return JSONResponse(status_code=422,
                            content={"error_fa": f"ورودی نامعتبر است: {message}"})

    @app.exception_handler(ValueError)
    async def _value_error(request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"error_fa": str(exc)})

    @app.post("/search")
    def search(payload: SearchPayload):
        return services.run_search(
            state, payload.query, payload.k, payload.method, payload.mode,
            payload.as_of, payload.expansion, payload.inference,
        )

    @app.get("/clause/{clause_id}")
    def clause(clause_id: str, as_of: Optional[str] = None):
        return services.clause_detail(state, clause_id, as_of)

    @app.get("/graph")
    def graph(ids: str = "", as_of: Optional[str] = None):
        id_list = [part.strip() for part in ids.split(",") if part.strip()]
        if not id_list:
            raise ApiError(400, "پارامتر ids الزامی است؛ شناسه بندها را با ویرگول جدا کنید.")
        return services.subgraph_view(state, id_list, as_of)

    @app.post("/compare")
    def compare(payload: ComparePayload):
        return services.run_compare(state, payload.query, payload.k,
                                    payload.method, payload.as_of)

    @app.post("/documents")
    def documents(payload: NewDocumentPayload):
        return services.add_circular(state, payload.model_dump())

    @app.get("/eval/results")
    def eval_results_route():
        return services.eval_results()

    app.mount("/eval/files", StaticFiles(directory=str(config.EVAL_RESULTS_DIR)),
              name="eval_files")
    app.mount("/", StaticFiles(directory=str(config.UI_STATIC_DIR), html=True),
              name="ui")
    return app


app = create_app()