from nocrag.chunks import SECTIONS, build_chunks, occupation_chunks
from nocrag.noc import Occupation, load_noc


def test_each_occupation_gives_cited_sections(noc_files):
    chunks = build_chunks(load_noc(*noc_files).values())
    assert [chunk.id for chunk in chunks[:3]] == [
        "21211:overview:en",
        "21211:duties:en",
        "21211:requirements:en",
    ]
    assert {chunk.section for chunk in chunks} <= set(SECTIONS)


def test_overview_has_title_definition_and_unique_example_titles(noc_files):
    overview = occupation_chunks(load_noc(*noc_files)["21211"])[0]
    assert overview.text.startswith("Data scientists. Data scientists use advanced analytics")
    assert overview.text.endswith(
        "Example job titles: data scientist; machine learning engineer; "
        "artificial intelligence (AI) consultant."
    )
    assert overview.text.count("data scientist;") == 1


def test_exclusions_are_not_searchable(noc_files):
    texts = " ".join(chunk.text for chunk in occupation_chunks(load_noc(*noc_files)["21211"]))
    assert "Software engineers and designers" not in texts


def test_duties_and_requirements_read_as_sentences(noc_files):
    _, duties, requirements = occupation_chunks(load_noc(*noc_files)["21232"])
    assert duties.text == "Write, modify, integrate and test software code."
    assert requirements.text == (
        "A bachelor's degree in computer science is usually required. "
        "Progression to senior positions is possible with experience."
    )


def test_empty_sections_are_skipped():
    bare = Occupation(code="99999", title="Example", definition="An example.", broad_category="")
    assert [chunk.section for chunk in occupation_chunks(bare)] == ["overview"]
    assert occupation_chunks(bare)[0].text == "Example. An example."


def test_french_passages_are_labelled_in_french(fr_noc_files):
    from nocrag.noc import FRENCH

    overview, duties, requirements = occupation_chunks(load_noc(*fr_noc_files, FRENCH)["21211"])
    assert overview.id == "21211:overview:fr" and overview.language == "fr"
    assert overview.text.endswith(
        "Exemples d'appellations d'emploi: scientifique de données; "
        "ingénieur/ingénieure en apprentissage automatique."
    )
    assert (
        duties.text == "préparer et extraire des données en utilisant un langage de programmation."
    )
