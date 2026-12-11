"""Miniature NOC 2021 files in the real format: UTF-8 with a byte order mark, same columns."""

from __future__ import annotations

import csv
import shutil

import pytest

from nocrag import noc

STRUCTURE_HEADER = [
    "Level",
    "Hierarchical structure",
    "Code - NOC 2021 V1.0",
    "Class title",
    "Class definition",
]
ELEMENTS_HEADER = [
    "Level",
    "Code - NOC 2021 V1.0",
    "Class title",
    "Element Type Label English",
    "Element Description English",
]

STRUCTURE_ROWS = [
    ["1", "Broad Category", "2", "Natural and applied sciences and related occupations", "..."],
    ["2", "Major Group", "21", "Professional occupations in natural and applied sciences", "..."],
    [
        "5",
        "Unit Group",
        "21211",
        "Data scientists",
        "Data scientists use advanced analytics technologies, including machine learning and "
        "predictive modelling, to support the identification of trends.",
    ],
    [
        "5",
        "Unit Group",
        "21232",
        "Software developers and programmers",
        "Software developers and programmers design, write and test computer programs.",
    ],
    ["1", "Broad Category", "6", "Sales and service occupations", "..."],
    [
        "5",
        "Unit Group",
        "65201",
        "Food counter attendants, kitchen helpers and related support occupations",
        "Food counter attendants prepare, heat and finish simple food items.",
    ],
]

ELEMENTS_ROWS = [
    ["21211", "Data scientists", "Illustrative example(s)", "data scientist "],
    ["21211", "Data scientists", "Illustrative example(s)", "machine learning engineer "],
    ["21211", "Data scientists", "All examples", "data scientist "],
    ["21211", "Data scientists", "All examples", "machine learning engineer "],
    ["21211", "Data scientists", "All examples", "artificial intelligence (AI) consultant "],
    ["21211", "Data scientists", "Inclusion(s)", "artificial intelligence (AI) consultant "],
    [
        "21211",
        "Data scientists",
        "Exclusion(s)",
        "Software engineers and designers  (See 21231 Software engineers and designers)",
    ],
    [
        "21211",
        "Data scientists",
        "Main duties",
        "This group performs some or all of the following duties: ",
    ],
    [
        "21211",
        "Data scientists",
        "Main duties",
        "Create advanced machine learning algorithms such as regression and clustering ",
    ],
    [
        "21211",
        "Data scientists",
        "Main duties",
        "Prepare and extract data using programming language ",
    ],
    [
        "21211",
        "Data scientists",
        "Employment requirements",
        "A master's or doctoral degree in machine learning, data science, or a related "
        "quantitative field is usually required. ",
    ],
    [
        "21232",
        "Software developers and programmers",
        "All examples",
        "web programmer ",
    ],
    [
        "21232",
        "Software developers and programmers",
        "All examples",
        "application programmer ",
    ],
    [
        "21232",
        "Software developers and programmers",
        "Main duties",
        "Write, modify, integrate and test software code ",
    ],
    [
        "21232",
        "Software developers and programmers",
        "Employment requirements",
        "A bachelor's degree in computer science is usually required. ",
    ],
    [
        "21232",
        "Software developers and programmers",
        "Additional information",
        "Progression to senior positions is possible with experience. ",
    ],
    [
        "65201",
        "Food counter attendants, kitchen helpers and related support occupations",
        "All examples",
        "kitchen helper ",
    ],
    [
        "65201",
        "Food counter attendants, kitchen helpers and related support occupations",
        "Main duties",
        "Prepare, heat and finish simple food items ",
    ],
]


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.fixture
def noc_files(tmp_path):
    structure = write_csv(tmp_path / "structure.csv", STRUCTURE_HEADER, STRUCTURE_ROWS)
    elements = write_csv(
        tmp_path / "elements.csv", ELEMENTS_HEADER, [["5", *row] for row in ELEMENTS_ROWS]
    )
    return structure, elements


FR_STRUCTURE_HEADER = [
    "Niveau",
    "Structure hiérarchique",
    "Code dela CNP 2021 v1.0",
    "Titres de classes",
    "Définitions de la classe",
]
FR_ELEMENTS_HEADER = [
    "Niveau",
    "Code de la CNP v1.0",
    "Titres de classes",
    "Nom du type d’élément Français",
    "Description d’élément Français",
]
FR_STRUCTURE_ROWS = [
    ["1", "Grande catégorie", "2", "Sciences naturelles et appliquées et domaines apparentés", ""],
    [
        "5",
        "Groupe de base",
        "21211",
        "Scientifiques de données",
        "Les scientifiques de données utilisent des technologies d'analyse avancées.",
    ],
    [
        "5",
        "Groupe de base",
        "21232",
        "Programmeurs/programmeuses et développeurs/développeuses en logiciel",
        "Les programmeurs et développeurs en logiciel conçoivent et testent des programmes.",
    ],
]
FR_ELEMENTS_ROWS = [
    ["21211", "Scientifiques de données", "Tous les exemples", "scientifique de données "],
    [
        "21211",
        "Scientifiques de données",
        "Tous les exemples",
        "ingénieur/ingénieure en apprentissage automatique ",
    ],
    [
        "21211",
        "Scientifiques de données",
        "Fonctions principales",
        "Ce groupe exerce une partie ou l'ensemble des fonctions suivantes : ",
    ],
    [
        "21211",
        "Scientifiques de données",
        "Fonctions principales",
        "préparer et extraire des données en utilisant un langage de programmation; ",
    ],
    [
        "21211",
        "Scientifiques de données",
        "Exclusion(s)",
        "Ingénieurs/ingénieures en logiciel  (Voir 21231 Ingénieurs/ingénieures en logiciel)",
    ],
    [
        "21211",
        "Scientifiques de données",
        "Conditions d'accès à la profession",
        "Une maîtrise en science des données est habituellement exigée. ",
    ],
    [
        "21232",
        "Programmeurs/programmeuses et développeurs/développeuses en logiciel",
        "Tous les exemples",
        "programmeur/programmeuse d'applications ",
    ],
]


@pytest.fixture
def fr_noc_files(tmp_path):
    structure = write_csv(tmp_path / "fr_structure.csv", FR_STRUCTURE_HEADER, FR_STRUCTURE_ROWS)
    elements = write_csv(
        tmp_path / "fr_elements.csv", FR_ELEMENTS_HEADER, [["5", *row] for row in FR_ELEMENTS_ROWS]
    )
    return structure, elements


class WordEncoder:
    """A deterministic stand-in for an embedding model: one dimension per word.

    ``synonyms`` maps a word to another one's dimension, which imitates what a
    real model learns (two wordings, one meaning) without downloading it.
    Calls are counted so tests can check when passages are encoded.
    """

    name = "test/word-encoder"

    def __init__(self, synonyms=None, dims=256):
        self.synonyms = synonyms or {}
        self.dims = dims
        self.passage_calls = 0
        self.query_calls = 0

    def _vector(self, text):
        import zlib

        import numpy as np

        from nocrag.bm25 import tokenize

        vector = np.zeros(self.dims, dtype=np.float32)
        for token in tokenize(text):
            token = self.synonyms.get(token, token)
            vector[zlib.crc32(token.encode()) % self.dims] += 1
        return vector

    def encode_queries(self, texts):
        import numpy as np

        self.query_calls += 1
        return np.stack([self._vector(text) for text in texts])

    def encode_passages(self, texts):
        import numpy as np

        self.passage_calls += 1
        return np.stack([self._vector(text) for text in texts])


@pytest.fixture
def word_encoder():
    return WordEncoder(synonyms={"staff": "helper", "cook": "food"})


@pytest.fixture
def data_dir(tmp_path, noc_files, fr_noc_files):
    data = tmp_path / "data"
    data.mkdir()
    for schema, (structure, elements) in ((noc.ENGLISH, noc_files), (noc.FRENCH, fr_noc_files)):
        shutil.copy(structure, data / schema.structure_file)
        shutil.copy(elements, data / schema.elements_file)
    return data
