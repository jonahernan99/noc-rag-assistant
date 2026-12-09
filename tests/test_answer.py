from types import SimpleNamespace

import pytest

from nocrag.answer import (
    FALLBACK_BETA,
    Answer,
    Segment,
    build_request,
    citation_problems,
    context_passages,
    parse_answer,
    render,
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


def _citation(chunk, text):
    return SimpleNamespace(
        type="search_result_location",
        source=source_id(chunk),
        title=f"NOC {chunk.code} {chunk.title}",
        cited_text=text,
        search_result_index=0,
        start_block_index=0,
        end_block_index=1,
    )


def _response(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, model="claude-opus-5-5")


def _text(text, *citations):
    return SimpleNamespace(type="text", text=text, citations=list(citations) or None)


RESPONSE = _response(
    SimpleNamespace(type="thinking", thinking="", signature="x"),
    _text("Programmers "),
    _text(
        "write, modify and test code",
        _citation(DUTIES, "Write, modify and test computer code."),
    ),
    _text(", and they usually need "),
    _text(
        "a bachelor's degree in computer science.",
        _citation(REQUIREMENTS, "A bachelor's degree in computer science is usually required."),
    ),
)


def test_parse_answer_keeps_each_run_with_its_citations():
    answer = parse_answer(RESPONSE)
    assert answer.text == (
        "Programmers write, modify and test code, and they usually need "
        "a bachelor's degree in computer science."
    )
    assert [len(segment.citations) for segment in answer.segments] == [0, 1, 0, 1]
    assert answer.sources == [source_id(DUTIES), source_id(REQUIREMENTS)]
    assert (answer.stop_reason, answer.model) == ("end_turn", "claude-opus-5-5")


def test_coverage_is_the_share_of_cited_characters():
    cited = Segment("efgh", (_citation(DUTIES, "x"),))
    answer = Answer((Segment("ab cd"), cited), "end_turn", "m")
    assert answer.coverage == pytest.approx(4 / 8)
    assert Answer((), "end_turn", "m").coverage == 0.0


def test_citation_problems_accepts_citations_into_the_passages_sent():
    answer = parse_answer(RESPONSE)
    assert citation_problems(answer, [OVERVIEW, DUTIES, REQUIREMENTS]) == []
    # The API joins the cited sentences without a space.
    joined = _citation(
        DUTIES, "Write, modify and test computer code.Prepare reports, e.g., test results."
    )
    joined_answer = parse_answer(_response(_text("Both.", joined)))
    assert citation_problems(joined_answer, [DUTIES]) == []


def test_citation_problems_flags_untraceable_citations():
    answer = parse_answer(
        _response(
            _text("Wrong passage.", _citation(OTHER, "Data scientists.")),
            _text("Wrong text.", _citation(DUTIES, "Manage teams.")),
        )
    )
    assert citation_problems(answer, [DUTIES]) == [
        "noc-2021/21211/overview/en was not among the passages sent",
        "noc-2021/21232/duties/en does not contain the cited text",
    ]


def test_render_numbers_sources_and_quotes_the_cited_sentences():
    assert render(parse_answer(RESPONSE)) == "\n".join(
        [
            "Programmers write, modify and test code[1], and they usually need "
            "a bachelor's degree in computer science.[2]",
            "",
            "Sources:",
            "[1] NOC 21232 Software developers and programmers (noc-2021/21232/duties/en)",
            '    "Write, modify and test computer code."',
            "[2] NOC 21232 Software developers and programmers (noc-2021/21232/requirements/en)",
            '    "A bachelor\'s degree in computer science is usually required."',
        ]
    )


def test_render_without_citations_is_the_plain_text():
    answer = parse_answer(_response(_text("  The passages do not say.  ")))
    assert render(answer) == "The passages do not say."
