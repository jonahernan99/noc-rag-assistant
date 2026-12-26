"""Search the NOC's example job titles one by one.

Each unit group lists example titles, 27,935 in English and 29,767 in French,
from "kitchen helper" to "cuisinier/cuisinière de restaurant". The passages
already contain them, but inside a long overview: a short employer title such
as "line cook" competes there with the definition and dozens of other titles,
and an embedding of the whole overview blurs them together. Indexed one per
entry, a title is compared with titles, the job the NOC index was built for.

An occupation is ranked by its best-matching title. Its hit still points to
the occupation's overview passage in the language of that title, so citations
keep pointing to NOC text and not to a bare title.

Only about 1% of the benchmark's employer titles are literally a NOC example
title, so the gain this brings is not an exact-match lookup.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from nocrag.bm25 import OccupationHit, rank_occupations
from nocrag.chunks import Chunk
from nocrag.noc import Occupation
from nocrag.retrievers import PassageIndex, Searcher

#: The ``section`` of title entries; they are search keys, not passages to cite.
SECTION = "title"
#: Titles searched per occupation requested: an occupation can have hundreds.
TITLES_PER_OCCUPATION = 200


def title_entries(occupations: Iterable[Occupation]) -> list[Chunk]:
    """One entry per distinct title of each occupation: its own title, then its examples."""
    entries = []
    for occupation in occupations:
        names = [occupation.title, *occupation.illustrative_examples, *occupation.examples]
        entries += [
            Chunk(occupation.code, occupation.title, SECTION, name, occupation.language)
            for name in dict.fromkeys(names)
        ]
    return entries


def title_searcher(index: PassageIndex, passages: Sequence[Chunk]) -> Searcher:
    """Occupations ranked by their best title in ``index``, citing their overview passage.

    ``passages`` supplies the overviews; a title whose occupation has no
    overview in that language falls back to the overview in any language.
    """
    overviews: dict[tuple[str, str], Chunk] = {}
    for chunk in passages:
        if chunk.section == "overview":
            overviews[(chunk.code, chunk.language)] = chunk
            overviews.setdefault((chunk.code, ""), chunk)

    def search(query: str, k: int) -> list[OccupationHit]:
        hits = rank_occupations(index.search(query, k=TITLES_PER_OCCUPATION * k), k=k)
        return [
            OccupationHit(
                hit.code,
                hit.title,
                hit.score,
                overviews.get((hit.code, hit.best.language))
                or overviews.get((hit.code, ""))
                or hit.best,
            )
            for hit in hits
        ]

    return search
