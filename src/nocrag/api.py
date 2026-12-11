"""HTTP API over the same retrieval and cited answers as the command line.

``nocrag serve`` loads the NOC passages and builds the index once, then
answers:

- ``GET /health``: whether the index is loaded and how many passages it holds;
- ``GET /search?q=...&k=5``: the ranked occupations with the passage to cite,
  as ``nocrag search --json`` prints them;
- ``POST /ask``: an answer from Claude with its citations, as ``nocrag ask
  --json`` prints it. ``"dry_run": true`` returns the API request instead,
  which needs no credentials.

An answer whose citations do not all trace to the passages sent is not
returned as cited: the API answers 502 with the problems, as the command
line exits with an error.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from nocrag import __version__, answer, noc
from nocrag.chunks import Chunk
from nocrag.retrievers import Searcher

Ask = Callable[[dict[str, Any]], Any]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(default=3, ge=1, le=10, description="Occupations whose passages Claude reads")
    effort: Literal["low", "medium", "high", "xhigh", "max"] = answer.DEFAULT_EFFORT
    dry_run: bool = Field(default=False, description="Return the API request without sending it")


def create_app(
    occupations: dict[str, noc.Occupation],
    chunks: Sequence[Chunk],
    search: Searcher,
    *,
    ask: Ask | None = None,
    model: str = answer.MODEL,
    retriever: str = "bm25",
) -> FastAPI:
    """The API over loaded passages and a searcher.

    ``ask`` sends a request to Claude and returns the response; without it,
    ``/ask`` only serves dry runs. Tests pass a stand-in.
    """
    from nocrag.cli import ClaudeError, search_results

    app = FastAPI(
        title="NOC RAG Assistant",
        version=__version__,
        description="Search Canada's National Occupational Classification (NOC 2021) and get "
        "answers that cite it.",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "passages": len(chunks),
            "occupations": len(occupations),
            "retriever": retriever,
            "answers": ask is not None,
        }

    @app.get("/search")
    def search_occupations(
        q: str = Query(min_length=1, max_length=200, description="A job title or a question"),
        k: int = Query(default=5, ge=1, le=20),
    ) -> list[dict[str, Any]]:
        return search_results(search(q, k), occupations)

    @app.post("/ask")
    def ask_question(body: AskRequest) -> dict[str, Any]:
        ranked = search(body.question, body.k)
        passages = answer.context_passages(ranked, chunks)
        if not passages:
            raise HTTPException(404, "No occupation matches the question")
        request = answer.build_request(body.question, passages, model=model, effort=body.effort)
        if body.dry_run:
            return {"request": request}
        if ask is None:
            raise HTTPException(503, 'Answers need the "answers" extra (the anthropic package)')
        try:
            reply = answer.parse_answer(ask(request))
        except ClaudeError as exc:
            raise HTTPException(502, str(exc)) from exc
        if reply.stop_reason == "refusal":
            raise HTTPException(502, "Claude declined to answer this question")
        problems = answer.citation_problems(reply, passages)
        if problems:
            raise HTTPException(502, {"error": "Citations do not trace", "problems": problems})
        return answer.as_json(body.question, reply, passages, problems)

    return app
