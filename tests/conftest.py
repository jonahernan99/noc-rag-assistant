"""Miniature NOC 2021 files in the real format: UTF-8 with a byte order mark, same columns."""

from __future__ import annotations

import csv

import pytest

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
