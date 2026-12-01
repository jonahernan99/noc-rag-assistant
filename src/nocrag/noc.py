"""Read the NOC 2021 Version 1.0 classification published by Statistics Canada.

Two CSV files describe the classification:

- the *classification structure*: one row per class at every level (broad
  category, major group, ..., unit group), with its title and definition;
- the *elements*: one row per item describing a unit group, such as a main
  duty, an employment requirement or an example job title.

Statistics Canada publishes both in English and in French, with the same
codes but different column names and labels; a ``Schema`` describes each
language. Only unit groups (five-digit codes) are occupations. The second
digit of a unit group's code is its TEER category (training, education,
experience and responsibilities), from 0 (management) to 5.
"""

from __future__ import annotations

import csv
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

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
class Schema:
    """Where one language's files live and how their columns and labels are spelled."""

    language: str
    base_url: str
    structure_file: str
    elements_file: str
    structure_code: str
    elements_code: str
    level: str
    title: str
    definition: str
    element_type: str
    element_text: str
    unit_group: str
    broad_category: str
    element_fields: dict[str, str]
    """Element type label -> Occupation field."""
    see: str
    """The word exclusions use to point at another unit group ("See 21231 ...")."""


ENGLISH = Schema(
    language="en",
    base_url="https://www.statcan.gc.ca/en/subjects/standard/noc/2021/indexV1",
    structure_file="noc-2021-v1.0-classification-structure.csv",
    elements_file="noc-2021-v1.0-elements.csv",
    structure_code="Code - NOC 2021 V1.0",
    elements_code="Code - NOC 2021 V1.0",
    level="Hierarchical structure",
    title="Class title",
    definition="Class definition",
    element_type="Element Type Label English",
    element_text="Element Description English",
    unit_group="Unit Group",
    broad_category="Broad Category",
    element_fields={
        "Main duties": "duties",
        "Employment requirements": "requirements",
        "All examples": "examples",
        "Illustrative example(s)": "illustrative_examples",
        "Inclusion(s)": "inclusions",
        "Exclusion(s)": "exclusions",
        "Additional information": "additional_information",
    },
    see="See",
)

FRENCH = Schema(
    language="fr",
    base_url="https://www.statcan.gc.ca/fr/sujets/norme/cnp/2021/indexV1",
    structure_file="cnp-2021-v1.0-structure-classification.csv",
    elements_file="cnp-2021-v1.0-elements.csv",
    # Both spellings are as published, including the missing space in "dela".
    structure_code="Code dela CNP 2021 v1.0",
    elements_code="Code de la CNP v1.0",
    level="Structure hiérarchique",
    title="Titres de classes",
    definition="Définitions de la classe",
    element_type="Nom du type d’élément Français",
    element_text="Description d’élément Français",
    unit_group="Groupe de base",
    broad_category="Grande catégorie",
    element_fields={
        "Fonctions principales": "duties",
        "Conditions d'accès à la profession": "requirements",
        "Tous les exemples": "examples",
        "Exemple(s) illustratif(s)": "illustrative_examples",
        "Inclusion(s)": "inclusions",
        "Exclusion(s)": "exclusions",
        "Renseignements supplémentaires": "additional_information",
    },
    see="Voir",
)

SCHEMAS = {schema.language: schema for schema in (ENGLISH, FRENCH)}

# English file names, kept for callers that only use the English files.
STRUCTURE_FILE = ENGLISH.structure_file
ELEMENTS_FILE = ENGLISH.elements_file


@dataclass(frozen=True)
class Occupation:
    """A NOC 2021 unit group and the elements that describe it, in one language."""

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
    language: str = "en"

    @property
    def teer(self) -> int:
        return int(self.code[1])


def clean(text: str) -> str:
    """Collapse whitespace; the source has trailing spaces and double spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_noc(
    structure_csv: str | Path, elements_csv: str | Path, schema: Schema = ENGLISH
) -> dict[str, Occupation]:
    """Unit groups by code, in code order, with their elements in source order."""
    structure = _rows(structure_csv)
    code = schema.structure_code
    broad = {
        row[code]: clean(row[schema.title])
        for row in structure
        if row[schema.level] == schema.broad_category
    }
    units = {row[code]: row for row in structure if row[schema.level] == schema.unit_group}
    if not units:
        raise ValueError(f"No unit groups in {structure_csv}")

    elements: dict[str, dict[str, list[str]]] = {unit: {} for unit in units}
    for row in _rows(elements_csv):
        unit, name = row[schema.elements_code], schema.element_fields.get(row[schema.element_type])
        if unit not in elements or name is None:
            continue
        text = clean(row[schema.element_text])
        if name == "duties":
            # The list opens with "This group performs ... following duties:"; French
            # duties end with a semicolon.
            if text.endswith(":"):
                continue
            text = text.rstrip(";").rstrip()
        if text:
            elements[unit].setdefault(name, []).append(text)

    see = re.compile(rf"\b{schema.see} (\d{{5}})\b")
    occupations = {}
    for unit in sorted(units):
        parts = elements[unit]
        related = []
        for text in parts.get("exclusions", []):
            for found in see.findall(text):
                if found not in related and found != unit:
                    related.append(found)
        occupations[unit] = Occupation(
            code=unit,
            title=clean(units[unit][schema.title]),
            definition=clean(units[unit][schema.definition]),
            broad_category=broad.get(unit[0], ""),
            related_codes=tuple(related),
            language=schema.language,
            **{name: tuple(values) for name, values in parts.items()},
        )
    return occupations


def load_language(data: str | Path, language: str) -> dict[str, Occupation]:
    """Occupations in ``language`` from the files ``download`` wrote into ``data``."""
    schema = SCHEMAS[language]
    structure, elements = Path(data) / schema.structure_file, Path(data) / schema.elements_file
    if not structure.exists() or not elements.exists():
        raise FileNotFoundError(
            f"NOC files ({language}) not found in {data}; run `nocrag download` first"
        )
    return load_noc(structure, elements, schema)


def download(
    dest: str | Path, *, overwrite: bool = False, schema: Schema = ENGLISH
) -> tuple[Path, Path]:
    """Download one language's structure and elements CSV files into ``dest``."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (schema.structure_file, schema.elements_file):
        path = dest / name
        if overwrite or not path.exists():
            request = urllib.request.Request(
                f"{schema.base_url}/{name}", headers={"User-Agent": "noc-rag-assistant"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
        paths.append(path)
    return paths[0], paths[1]
