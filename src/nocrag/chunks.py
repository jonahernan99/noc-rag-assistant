"""Split occupations into the passages that retrieval searches and answers cite.

Each unit group gives up to three passages, so an answer can cite the part of
the NOC it relies on:

- ``overview``: title, definition and example job titles;
- ``duties``: the main duties;
- ``requirements``: employment requirements and additional information.

Exclusions are left out of the searchable text on purpose: they name *other*
occupations ("Software engineers and designers (See 21231 ...)"), so indexing
them would make a unit group match queries about the occupations it excludes.

Passages carry the language of the occupation they come from, so an English
and a French passage of the same unit group can both be indexed and cited.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from nocrag.noc import Occupation

SECTIONS: tuple[str, ...] = ("overview", "duties", "requirements")

#: How the overview introduces the example titles, per language.
EXAMPLES_LABEL = {"en": "Example job titles", "fr": "Exemples d'appellations d'emploi"}


@dataclass(frozen=True)
class Chunk:
    """A passage of one occupation's NOC description."""

    code: str
    title: str
    section: str
    text: str
    language: str = "en"

    @property
    def id(self) -> str:
        return f"{self.code}:{self.section}:{self.language}"


def occupation_chunks(occupation: Occupation) -> list[Chunk]:
    """The occupation's passages, skipping sections with no content."""
    titles = list(dict.fromkeys([*occupation.illustrative_examples, *occupation.examples]))
    overview = f"{occupation.title}. {occupation.definition}"
    if titles:
        label = EXAMPLES_LABEL[occupation.language]
        overview += f" {label}: {'; '.join(titles)}."
    texts = {
        "overview": overview,
        "duties": " ".join(f"{duty}." for duty in occupation.duties),
        "requirements": " ".join(
            f"{item}" if item.endswith(".") else f"{item}."
            for item in (*occupation.requirements, *occupation.additional_information)
        ),
    }
    return [
        Chunk(occupation.code, occupation.title, section, text, occupation.language)
        for section, text in texts.items()
        if text
    ]


def build_chunks(occupations: Iterable[Occupation]) -> list[Chunk]:
    """Passages of every occupation, in occupation then section order."""
    return [chunk for occupation in occupations for chunk in occupation_chunks(occupation)]
