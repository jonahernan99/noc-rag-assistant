import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from nocrag import answer, cli  # noqa: E402
from nocrag.api import create_app  # noqa: E402
from nocrag.bm25 import BM25Index  # noqa: E402
from nocrag.retrievers import index_searcher  # noqa: E402

QUESTION = "What do software programmers need to study?"


def _reply(cited_source="noc-2021/21232/requirements/en", stop_reason="end_turn"):
    citation = SimpleNamespace(
        type="search_result_location",
        source=cited_source,
        title="NOC 21232 Software developers and programmers: Employment requirements",
        cited_text="A bachelor's degree in computer science is usually required.",
    )
    return SimpleNamespace(
        model="claude-opus-5-5",
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="text", text="They usually need ", citations=None),
            SimpleNamespace(
                type="text", text="a bachelor's degree in computer science.", citations=[citation]
            ),
        ],
    )


@pytest.fixture
def loaded(data_dir):
    occupations, chunks = cli.load_passages(data_dir, ["en"])
    return occupations, chunks, index_searcher(BM25Index(chunks))


@pytest.fixture
def claude():
    """A stand-in for the API call: it records the requests and returns ``state["reply"]``."""
    state = {"reply": _reply(), "sent": []}

    def ask(request):
        state["sent"].append(request)
        reply = state["reply"]
        if isinstance(reply, Exception):
            raise reply
        return reply

    return ask, state


@pytest.fixture
def client(loaded, claude):
    return TestClient(create_app(*loaded, ask=claude[0]))


def test_health_reports_what_is_loaded(loaded):
    occupations, chunks, _ = loaded
    response = TestClient(create_app(*loaded)).get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "passages": len(chunks),
        "occupations": len(occupations),
        "retriever": "bm25",
        "answers": False,
    }


def test_search_matches_the_command_line(client, loaded):
    occupations, _, search = loaded
    response = client.get("/search", params={"q": "kitchen helper", "k": 2})
    assert response.status_code == 200
    results = response.json()
    assert results == cli.search_results(search("kitchen helper", 2), occupations)
    assert (results[0]["code"], results[0]["section"]) == ("65201", "overview")


def test_search_without_matches_is_an_empty_list(client):
    assert client.get("/search", params={"q": "astronaut"}).json() == []


@pytest.mark.parametrize("params", [{}, {"q": ""}, {"q": "nurse", "k": 0}, {"q": "nurse", "k": 21}])
def test_search_rejects_bad_parameters(client, params):
    assert client.get("/search", params=params).status_code == 422


def test_ask_dry_run_returns_the_request_without_calling_claude(client, claude):
    response = client.post("/ask", json={"question": QUESTION, "k": 1, "dry_run": True})
    assert response.status_code == 200
    request = response.json()["request"]
    assert request["model"] == answer.MODEL
    assert request["output_config"] == {"effort": answer.DEFAULT_EFFORT}
    assert claude[1]["sent"] == []


def test_ask_returns_the_cited_answer(client, claude):
    response = client.post("/ask", json={"question": QUESTION, "k": 1, "effort": "medium"})
    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == "They usually need a bachelor's degree in computer science."
    assert result["citations"][0]["source"] == "noc-2021/21232/requirements/en"
    assert result["problems"] == [] and result["coverage"] == 0.7
    (request,) = claude[1]["sent"]
    assert request["output_config"] == {"effort": "medium"}


def test_ask_rejects_an_unknown_effort_and_an_empty_question(client):
    assert client.post("/ask", json={"question": QUESTION, "effort": "huge"}).status_code == 422
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_with_no_matching_occupation_is_not_found(client, claude):
    assert client.post("/ask", json={"question": "astronaut"}).status_code == 404
    assert claude[1]["sent"] == []


def test_ask_without_answers_serves_only_dry_runs(loaded):
    client = TestClient(create_app(*loaded))
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 503
    assert '"answers" extra' in response.json()["detail"]
    assert client.post("/ask", json={"question": QUESTION, "dry_run": True}).status_code == 200


def test_ask_refuses_an_answer_whose_citations_do_not_trace(client, claude):
    claude[1]["reply"] = _reply(cited_source="noc-2021/99999/duties/en")
    response = client.post("/ask", json={"question": QUESTION, "k": 1})
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["error"] == "Citations do not trace"
    assert "99999/duties/en was not among the passages sent" in detail["problems"][0]


def test_ask_reports_a_refusal(client, claude):
    claude[1]["reply"] = _reply(stop_reason="refusal")
    response = client.post("/ask", json={"question": QUESTION, "k": 1})
    assert response.status_code == 502
    assert "declined" in response.json()["detail"]


def test_ask_reports_an_api_failure(client, claude):
    claude[1]["reply"] = cli.ClaudeError("could not reach the Claude API; check the connection")
    response = client.post("/ask", json={"question": QUESTION, "k": 1})
    assert response.status_code == 502
    assert response.json()["detail"].startswith("could not reach the Claude API")


def _serve_args(data_dir, *extra):
    return cli.build_parser().parse_args(["serve", "--data", str(data_dir), *extra])


def test_build_app_turns_answers_on_when_anthropic_is_installed(data_dir):
    pytest.importorskip("anthropic")
    client = TestClient(cli.build_app(_serve_args(data_dir, "--languages", "en")))
    health = client.get("/health").json()
    assert health["answers"] is True and health["retriever"] == "bm25"


def test_build_app_without_anthropic_serves_only_dry_runs(data_dir, monkeypatch):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    client = TestClient(cli.build_app(_serve_args(data_dir)))
    assert client.get("/health").json()["answers"] is False


def test_serve_runs_uvicorn_on_the_given_address(data_dir, monkeypatch, capsys):
    uvicorn = pytest.importorskip("uvicorn")
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: calls.append((app, host, port)))
    args = ["serve", "--data", str(data_dir), "--host", "0.0.0.0", "--port", "9000"]
    assert cli.main(args) == cli.EXIT_OK
    ((app, host, port),) = calls
    assert (host, port) == ("0.0.0.0", 9000)
    assert app.title == "NOC RAG Assistant"
    assert "http://0.0.0.0:9000" in capsys.readouterr().out


def test_serve_without_the_api_extra_explains_it(data_dir, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    assert cli.main(["serve", "--data", str(data_dir)]) == cli.EXIT_ERROR
    assert '"api" extra' in capsys.readouterr().err


def test_build_app_names_the_title_search_it_serves(data_dir, monkeypatch):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    args = _serve_args(data_dir, "--titles", "--titles-weight", "0.7")
    client = TestClient(cli.build_app(args))
    assert client.get("/health").json()["retriever"] == "bm25 + titles w=0.7"
    hits = client.get("/search", params={"q": "kitchen helper", "k": 1}).json()
    assert hits[0]["code"] == "65201"
