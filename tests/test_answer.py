import pytest

from nocrag.answer import (
    FALLBACK_BETA,
    build_request,
    context_passages,
    search_result_blocks,
    sentences,
    source_id,
)
from nocrag.bm25 import OccupationHit
from nocrag.chunks import Chunk

OVERVIEW = Chunk(
    "21232",
    "Software developers and programmers",
    "overview",
    "Software developers and programmers. They design, write and test computer programs. "
    "Example job titles: programmer; web developer.",
)
DUTIES = Chunk(
    "21232",
    "Software developers and programmers",
    "duties",
    "Write, modify and test computer code. Prepare reports, e.g., test results.",
)
REQUIREMENTS = Chunk(
    "21232",
    "Software developers and programmers",
    "requirements",
    "A bachelor's degree in computer science is usually required.",
)
FRENCH = Chunk(
    "21232",
    "Développeurs/développeuses et programmeurs/programmeuses de logiciels",
    "duties",
    "Écrire, modifier et tester du code informatique.",
    "fr",
)
OTHER = Chunk("21211", "Data scientists", "overview", "Data scientists. They analyse data.")
CHUNKS = [OVERVIEW, DUTIES, REQUIREMENTS, FRENCH, OTHER]


def test_sentences_split_at_sentence_ends_only():
    assert sentences(OVERVIEW.text) == [
        "Software developers and programmers.",
        "They design, write and test computer programs.",
        "Example job titles: programmer; web developer.",
    ]
    assert sentences(DUTIES.text) == [
        "Write, modify and test computer code.",
        "Prepare reports, e.g., test results.",
    ]
    assert sentences("Écrire du code. Établir des plans.") == [
        "Écrire du code.",
        "Établir des plans.",
    ]
    assert sentences("   ") == []


def test_context_passages_send_the_whole_occupation_in_the_language_that_matched():
    ranked = [
        OccupationHit("21232", OVERVIEW.title, 2.0, DUTIES),
        OccupationHit("21211", OTHER.title, 1.0, OTHER),
    ]
    assert context_passages(ranked, CHUNKS) == [OVERVIEW, DUTIES, REQUIREMENTS, OTHER]
    french = [OccupationHit("21232", FRENCH.title, 2.0, FRENCH)]
    assert context_passages(french, CHUNKS) == [FRENCH]


def test_search_result_blocks_cite_one_sentence_at_a_time():
    (block,) = search_result_blocks([DUTIES])
    assert block == {
        "type": "search_result",
        "source": "noc-2021/21232/duties/en",
        "title": "NOC 21232 Software developers and programmers: Main duties",
        "content": [
            {"type": "text", "text": "Write, modify and test computer code."},
            {"type": "text", "text": "Prepare reports, e.g., test results."},
        ],
        "citations": {"enabled": True},
    }
    (french,) = search_result_blocks([FRENCH])
    assert french["title"].endswith(": Fonctions principales")
    assert source_id(FRENCH) == "noc-2021/21232/duties/fr"


def test_build_request_puts_the_passages_before_the_question():
    request = build_request("What do programmers do?", [OVERVIEW, DUTIES])
    assert request["model"] == "claude-opus-5-5"
    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "low"}
    assert (request["betas"], request["fallbacks"]) == ([FALLBACK_BETA], "default")
    (message,) = request["messages"]
    assert message["role"] == "user"
    *results, question = message["content"]
    assert [block["source"] for block in results] == [source_id(OVERVIEW), source_id(DUTIES)]
    assert question == {"type": "text", "text": "What do programmers do?"}


def test_build_request_only_asks_for_a_fallback_where_the_model_supports_it():
    request = build_request("What do programmers do?", [DUTIES], model="claude-haiku-5-5")
    assert "fallbacks" not in request and "betas" not in request


@pytest.mark.parametrize(
    ("question", "passages", "effort"),
    [("  ", [DUTIES], "low"), ("Duties?", [], "low"), ("Duties?", [DUTIES], "extreme")],
)
def test_build_request_rejects_bad_input(question, passages, effort):
    with pytest.raises(ValueError):
        build_request(question, passages, effort=effort)
