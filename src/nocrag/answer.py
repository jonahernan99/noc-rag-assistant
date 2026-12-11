"""Answers written by Claude from retrieved NOC passages, with citations.

Retrieval picks the occupations. Every passage of those occupations, in the
language of the occupation's best passage, goes to Claude as a
``search_result`` block, and the API attaches citations to the parts of the
answer that rely on them. The whole occupation is sent, not only the passage
that matched: a question about education can match an occupation through its
overview while the answer sits in its requirements.

Each passage is split into sentences, one text block each. A citation points
at whole blocks, so sentences let it name the duty or requirement it relies
on instead of a whole section.

Nothing in this module calls the API: ``build_request`` returns the arguments
for ``client.beta.messages.create``, the CLI sends them, and ``parse_answer``
reads the response into text runs with the passages each one cites.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from nocrag.bm25 import OccupationHit
from nocrag.chunks import SECTIONS, Chunk

MODEL = "claude-opus-5-5"
#: Short answers from a few passages need little reasoning; ``--effort`` raises it.
DEFAULT_EFFORT = "low"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
MAX_TOKENS = 16000
#: Models for which the API can rerun a declined request on a fallback model.
FALLBACK_MODELS = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-sonnet-5-5",
    }
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = (
    "You answer questions about Canada's National Occupational Classification (NOC 2021) "
    "using only the NOC passages provided with each question. Answer in the language of "
    "the question, in a few sentences or a short list. If the passages do not answer the "
    "question, say so plainly instead of drawing on outside knowledge."
)

SECTION_TITLES = {
    "en": {
        "overview": "Overview",
        "duties": "Main duties",
        "requirements": "Employment requirements",
    },
    "fr": {
        "overview": "Aperçu",
        "duties": "Fonctions principales",
        "requirements": "Conditions d'accès à la profession",
    },
}

# A sentence ends at . ! or ? followed by whitespace and a capital letter, digit or
# bracket; "e.g., Java" and "Example job titles: a; b; c." stay in one piece.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9(])")


def sentences(text: str) -> list[str]:
    """The sentences of a passage, the smallest unit a citation can point to."""
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]


def source_id(chunk: Chunk) -> str:
    """A stable identifier for a passage, returned in the citations that point to it."""
    return f"noc-2021/{chunk.code}/{chunk.section}/{chunk.language}"


def passage_title(chunk: Chunk) -> str:
    section = SECTION_TITLES.get(chunk.language, SECTION_TITLES["en"])[chunk.section]
    return f"NOC {chunk.code} {chunk.title}: {section}"


def context_passages(ranked: Sequence[OccupationHit], chunks: Sequence[Chunk]) -> list[Chunk]:
    """Every passage of the ranked occupations, in the language of each one's best passage.

    Occupations keep their rank order and passages their section order.
    """
    by_key = {(chunk.code, chunk.language, chunk.section): chunk for chunk in chunks}
    return [
        by_key[key]
        for hit in ranked
        for section in SECTIONS
        if (key := (hit.code, hit.best.language, section)) in by_key
    ]


def search_result_blocks(passages: Sequence[Chunk]) -> list[dict[str, Any]]:
    """One citable ``search_result`` block per passage, one text block per sentence."""
    return [
        {
            "type": "search_result",
            "source": source_id(chunk),
            "title": passage_title(chunk),
            "content": [{"type": "text", "text": sentence} for sentence in sentences(chunk.text)],
            "citations": {"enabled": True},
        }
        for chunk in passages
    ]


def build_request(
    question: str,
    passages: Sequence[Chunk],
    *,
    model: str = MODEL,
    effort: str = DEFAULT_EFFORT,
) -> dict[str, Any]:
    """Keyword arguments for ``client.beta.messages.create``.

    The passages come before the question in the user turn. Models that support
    it get a server-side fallback, so a request a safety classifier declines is
    retried on another model instead of failing.
    """
    if not question.strip():
        raise ValueError("The question is empty")
    if not passages:
        raise ValueError("Retrieval found no passages to answer from")
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {', '.join(EFFORTS)}")
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM_PROMPT,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort},
        "messages": [
            {
                "role": "user",
                "content": [*search_result_blocks(passages), {"type": "text", "text": question}],
            }
        ],
    }
    if model in FALLBACK_MODELS:
        request["betas"] = [FALLBACK_BETA]
        request["fallbacks"] = "default"
    return request


@dataclass(frozen=True)
class Citation:
    """A span of a passage that part of the answer relies on."""

    source: str
    title: str
    cited_text: str


@dataclass(frozen=True)
class Segment:
    """A run of answer text and the citations attached to it (none if uncited)."""

    text: str
    citations: tuple[Citation, ...] = ()


@dataclass(frozen=True)
class Answer:
    segments: tuple[Segment, ...]
    stop_reason: str
    model: str

    @property
    def text(self) -> str:
        return "".join(segment.text for segment in self.segments)

    @property
    def sources(self) -> list[str]:
        """Cited passage identifiers, in order of first citation."""
        return list(
            dict.fromkeys(
                citation.source for segment in self.segments for citation in segment.citations
            )
        )

    @property
    def coverage(self) -> float:
        """Share of the answer's non-space characters that carry a citation.

        Uncited text is not wrong by itself (linking words, a closing remark),
        but a low share means the answer leans on something other than the
        passages.
        """
        total = sum(len("".join(segment.text.split())) for segment in self.segments)
        cited = sum(
            len("".join(segment.text.split())) for segment in self.segments if segment.citations
        )
        return cited / total if total else 0.0


def parse_answer(response: Any) -> Answer:
    """Read a Messages API response: text blocks and their search-result citations.

    Thinking and fallback blocks are skipped. The response is read by
    attribute, so SDK objects and test doubles both work.
    """
    segments = []
    for block in response.content:
        if block.type != "text":
            continue
        citations = tuple(
            Citation(citation.source, citation.title or "", citation.cited_text)
            for citation in (getattr(block, "citations", None) or [])
            if citation.type == "search_result_location"
        )
        segments.append(Segment(block.text, citations))
    return Answer(tuple(segments), response.stop_reason, response.model)


def citation_problems(answer: Answer, passages: Sequence[Chunk]) -> list[str]:
    """Citations that do not point into the passages sent with the question.

    The API builds citations from the request, so this should come back empty;
    it is checked anyway, because an answer whose citations cannot be traced
    to a passage should not be shown as cited.
    """
    # Whitespace is ignored: the API joins the cited sentences without a separator.
    texts = {source_id(chunk): "".join(chunk.text.split()) for chunk in passages}
    problems = []
    for segment in answer.segments:
        for citation in segment.citations:
            if citation.source not in texts:
                problems.append(f"{citation.source} was not among the passages sent")
            elif "".join(citation.cited_text.split()) not in texts[citation.source]:
                problems.append(f"{citation.source} does not contain the cited text")
    return problems


def as_json(
    question: str, answer: Answer, passages: Sequence[Chunk], problems: Sequence[str]
) -> dict[str, Any]:
    """The answer as data, as ``ask --json`` and the API return it."""
    return {
        "question": question,
        "model": answer.model,
        "stop_reason": answer.stop_reason,
        "answer": answer.text,
        "coverage": round(answer.coverage, 4),
        "passages": [source_id(chunk) for chunk in passages],
        "citations": [
            asdict(citation) for segment in answer.segments for citation in segment.citations
        ],
        "problems": list(problems),
    }


def render(answer: Answer) -> str:
    """The answer with a numbered marker after each cited run, then the cited sentences."""
    numbers = {source: n for n, source in enumerate(answer.sources, start=1)}
    body = "".join(
        segment.text
        + "".join(f"[{numbers[s]}]" for s in dict.fromkeys(c.source for c in segment.citations))
        for segment in answer.segments
    ).strip()
    if not numbers:
        return body
    quoted: dict[str, tuple[str, list[str]]] = {}
    for segment in answer.segments:
        for citation in segment.citations:
            title, texts = quoted.setdefault(citation.source, (citation.title, []))
            if citation.cited_text not in texts:
                texts.append(citation.cited_text)
    lines = [body, "", "Sources:"]
    for source, (title, texts) in quoted.items():
        lines.append(f"[{numbers[source]}] {title} ({source})")
        lines.extend(f'    "{text.strip()}"' for text in texts)
    return "\n".join(lines)
