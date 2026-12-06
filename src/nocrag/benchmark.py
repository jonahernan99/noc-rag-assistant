"""A retrieval benchmark built from real job postings.

Canada's Job Bank publishes every posting with two titles: ``Job Title``, a
standard title taken from the NOC index (74% of them are NOC example titles,
so they would make retrieval trivial), and ``Original Job Title``, the title
the employer wrote, such as "General Operator - Valley Farms". Each posting
also carries the NOC 2021 code it was classified under. The employer titles
and their codes make a labelled set of realistic queries: given the title,
retrieval should rank the posting's occupation first.

The labels are noisy: postings with the same title are not always given the
same code. Each case keeps the share of its postings that agree with its
majority code, so the noise can be measured instead of ignored.
"""

from __future__ import annotations

import csv
import html
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from nocrag.noc import Occupation

TITLE_COLUMN = "Original Job Title"
CODE_COLUMN = "NOC21 Code"

#: The fifteen tech unit groups used in the toronto-tech-job-market project.
TECH_CODES = frozenset(
    {
        "21210", "21211", "21223", "21230", "21231", "21232", "22222", "21233",
        "21234", "21220", "21221", "21222", "21311", "22220", "22221",
    }
)  # fmt: skip

CASE_FIELDS = ("title", "code", "postings", "agreement", "in_noc_examples")

#: Accented letters, or French words that rarely appear in English job titles.
FRENCH_HINTS = re.compile(
    r"[àâçéèêëîïôûùüÿœ]|\b(ou|et|de|du|des|la|le|les|en|préposé|commis|ouvrier|conseiller|"
    r"conseillère|technicien|technicienne|adjoint|adjointe|gérant|gérante|vendeur|vendeuse)\b"
)


def looks_french(title: str) -> bool:
    """A rough language check for titles: Job Bank has many French-only postings."""
    return bool(FRENCH_HINTS.search(title))


def normalize_title(text: str) -> str:
    """Lowercase, unescape HTML entities (some are escaped twice) and collapse whitespace."""
    for _ in range(3):
        unescaped = html.unescape(text)
        if unescaped == text:
            break
        text = unescaped
    text = re.sub(r"\s+", " ", text).strip().lower()
    return "" if text in ("", "na") else text


def read_jobbank(paths: Iterable[str | Path]) -> Counter[tuple[str, str]]:
    """Count postings per (normalized employer title, NOC code) in Job Bank monthly files.

    The files are UTF-16, tab-separated, one row per posting and location.
    Rows without an employer title or a five-digit code are skipped.
    """
    counts: Counter[tuple[str, str]] = Counter()
    for path in paths:
        with Path(path).open(encoding="utf-16", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                title = normalize_title(row.get(TITLE_COLUMN) or "")
                code = (row.get(CODE_COLUMN) or "").strip()
                if title and re.fullmatch(r"\d{5}", code):
                    counts[title, code] += 1
    return counts


@dataclass(frozen=True)
class Case:
    """One benchmark query: an employer title and the occupation it was posted under."""

    title: str
    code: str
    postings: int
    agreement: float
    """Share of the title's postings classified under ``code``, its majority code."""
    in_noc_examples: bool
    """Whether the title is literally one of the NOC's example titles (an easy case)."""


def build_cases(
    counts: Mapping[tuple[str, str], int],
    occupations: Mapping[str, Occupation],
    *,
    sample: int | None = 2000,
    seed: int = 0,
    codes: frozenset[str] | None = None,
    examples: Iterable[str] | None = None,
    exclude: Iterable[str] = (),
) -> list[Case]:
    """One case per distinct title, labelled with its majority code; optionally sampled.

    Ties between codes go to the lowest code. Titles whose majority code is not
    a NOC 2021 unit group, or not in ``codes`` when given, are dropped.
    Sampling is uniform over the remaining distinct titles and reproducible for
    a given ``seed``; cases are returned sorted by title. ``examples`` are the
    NOC example titles that mark easy cases (default: those of ``occupations``;
    pass both languages' examples for French titles). Titles in ``exclude``
    (for example those of another benchmark) are dropped before sampling, so a
    development sample can be drawn that shares no title with a test set.
    """
    by_title: dict[str, Counter[str]] = defaultdict(Counter)
    for (title, code), count in counts.items():
        by_title[title][code] += count
    if examples is None:
        examples = (e for o in occupations.values() for e in o.examples)
    examples = {normalize_title(e) for e in examples}
    excluded = {normalize_title(title) for title in exclude}

    cases = []
    for title in sorted(by_title):
        title_codes = by_title[title]
        if title in excluded:
            continue
        code, top = min(title_codes.items(), key=lambda item: (-item[1], item[0]))
        if code not in occupations or (codes is not None and code not in codes):
            continue
        total = sum(title_codes.values())
        cases.append(Case(title, code, total, round(top / total, 4), title in examples))
    if sample is not None and sample < len(cases):
        cases = sorted(random.Random(seed).sample(cases, sample), key=lambda case: case.title)
    return cases


def write_cases(cases: Iterable[Case], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CASE_FIELDS)
        for case in cases:
            writer.writerow(
                [case.title, case.code, case.postings, case.agreement, int(case.in_noc_examples)]
            )


def read_cases(path: str | Path) -> list[Case]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return [
            Case(
                title=row["title"],
                code=row["code"],
                postings=int(row["postings"]),
                agreement=float(row["agreement"]),
                in_noc_examples=row["in_noc_examples"] == "1",
            )
            for row in csv.DictReader(handle)
        ]
