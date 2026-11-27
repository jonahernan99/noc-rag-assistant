"""Read the NOC 2021 Version 1.0 classification published by Statistics Canada.

Two CSV files describe the classification:

- the *classification structure*: one row per class at every level (broad
  category, major group, ..., unit group), with its title and definition;
- the *elements*: one row per item describing a unit group, such as a main
  duty, an employment requirement or an example job title.

Only unit groups (five-digit codes) are occupations. The second digit of a
unit group's code is its TEER category (training, education, experience and
responsibilities), from 0 (management) to 5.
"""

from __future__ import annotations

import csv
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

BASE_URL = "https://www.statcan.gc.ca/en/subjects/standard/noc/2021/indexV1"
STRUCTURE_FILE = "noc-2021-v1.0-classification-structure.csv"
ELEMENTS_FILE = "noc-2021-v1.0-elements.csv"

CODE = "Code - NOC 2021 V1.0"

#: Element type label -> Occupation field.
ELEMENT_FIELDS = {
    "Main duties": "duties",
    "Employment requirements": "requirements",
    "All examples": "examples",
    "Illustrative example(s)": "illustrative_examples",
    "Inclusion(s)": "inclusions",
    "Exclusion(s)": "exclusions",
    "Additional information": "additional_information",
}

TEER_LABELS = {
    0: "Management occupations",
    1: "Usually requires a university degree",
    2: "Usually requires a college diploma or apprenticeship training of two or more years, "
    "or supervisory occupations",
    3: "Usually requires a college diploma or apprenticeship training of less than two years, "
    "or more than six months of on-the-job training",
    4: "Usually requires a secondary school diploma, or several weeks of on-the-job training",
    5: "Usually requires short-term work demonstration and no formal education",
}


@dataclass(frozen=True)
class Occupation:
    """A NOC 2021 unit group and the elements that describe it."""

    code: str
    title: str
    definition: str
    broad_category: str
    duties: tuple[str, ...] = ()
    requirements: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()
    illustrative_examples: tuple[str, ...] = ()
    inclusions: tuple[str, ...] = ()
    exclusions: tuple[str, ...] = ()
    additional_information: tuple[str, ...] = ()
    related_codes: tuple[str, ...] = field(default=())
    """Unit groups named in the exclusions ("See 21231 ..."), often confused with this one."""

    @property
    def teer(self) -> int:
        return int(self.code[1])


def clean(text: str) -> str:
    """Collapse whitespace; the source has trailing spaces and double spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_noc(structure_csv: str | Path, elements_csv: str | Path) -> dict[str, Occupation]:
    """Unit groups by code, in code order, with their elements in source order."""
    structure = _rows(structure_csv)
    broad = {
        row[CODE]: clean(row["Class title"])
        for row in structure
        if row["Hierarchical structure"] == "Broad Category"
    }
    units = {row[CODE]: row for row in structure if row["Hierarchical structure"] == "Unit Group"}
    if not units:
        raise ValueError(f"No unit groups in {structure_csv}")

    elements: dict[str, dict[str, list[str]]] = {code: {} for code in units}
    for row in _rows(elements_csv):
        code, label = row[CODE], row["Element Type Label English"]
        name = ELEMENT_FIELDS.get(label)
        if code not in elements or name is None:
            continue
        text = clean(row["Element Description English"])
        # "This group performs some or all of the following duties:" introduces the list.
        if not text or (name == "duties" and text.endswith(":")):
            continue
        elements[code].setdefault(name, []).append(text)

    occupations = {}
    for code in sorted(units):
        parts = elements[code]
        exclusions = parts.get("exclusions", [])
        related = []
        for text in exclusions:
            for found in re.findall(r"\bSee (\d{5})\b", text):
                if found not in related and found != code:
                    related.append(found)
        occupations[code] = Occupation(
            code=code,
            title=clean(units[code]["Class title"]),
            definition=clean(units[code]["Class definition"]),
            broad_category=broad.get(code[0], ""),
            related_codes=tuple(related),
            **{name: tuple(values) for name, values in parts.items()},
        )
    return occupations


def download(dest: str | Path, *, overwrite: bool = False) -> tuple[Path, Path]:
    """Download the structure and elements CSV files into ``dest``; return their paths."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (STRUCTURE_FILE, ELEMENTS_FILE):
        path = dest / name
        if overwrite or not path.exists():
            request = urllib.request.Request(
                f"{BASE_URL}/{name}", headers={"User-Agent": "noc-rag-assistant"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
        paths.append(path)
    return paths[0], paths[1]
