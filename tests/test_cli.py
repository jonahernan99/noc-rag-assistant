import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nocrag import cli, noc
from nocrag.benchmark import read_cases
from nocrag.cli import EXIT_ERROR, EXIT_OK, main


def test_search_prints_ranked_occupations_with_the_cited_passage(data_dir, capsys):
    assert main(["search", "machine learning engineer", "--data", str(data_dir)]) == EXIT_OK
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("1. 21211 Data scientists (TEER 1, score ")
    assert "[overview, en] Data scientists. Data scientists use advanced analytics" in out


def test_search_json_output(data_dir, capsys):
    code = main(["search", "kitchen helper", "--data", str(data_dir), "-k", "1", "--json"])
    assert code == EXIT_OK
    (result,) = json.loads(capsys.readouterr().out)
    assert (result["code"], result["teer"], result["section"]) == ("65201", 5, "overview")
    assert result["passage"].startswith("Food counter attendants")


def test_search_without_matches(data_dir, capsys):
    assert main(["search", "astronaut", "--data", str(data_dir)]) == EXIT_OK
    assert "No occupation shares a term" in capsys.readouterr().out


def test_search_without_data_is_an_error(tmp_path, capsys):
    assert main(["search", "nurse", "--data", str(tmp_path)]) == EXIT_ERROR
    assert "run `nocrag download` first" in capsys.readouterr().err


def test_download_fetches_each_language(tmp_path, monkeypatch, capsys):
    def fake_download(data, overwrite, schema):
        return (tmp_path / f"{schema.language}-a.csv", tmp_path / f"{schema.language}-b.csv")

    monkeypatch.setattr(noc, "download", fake_download)
    assert main(["download", "--data", str(tmp_path)]) == EXIT_OK
    printed = [Path(line).name for line in capsys.readouterr().out.split()]
    assert printed == ["en-a.csv", "en-b.csv", "fr-a.csv", "fr-b.csv"]
    assert main(["download", "--data", str(tmp_path), "--languages", "fr"]) == EXIT_OK
    assert len(capsys.readouterr().out.split()) == 2


def test_french_queries_find_french_passages(data_dir, capsys):
    code = main(["search", "ingénieure en apprentissage automatique", "--data", str(data_dir)])
    assert code == EXIT_OK
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("1. 21211 Scientifiques de données")
    assert "[overview, fr]" in out


def test_english_only_index_needs_only_the_english_files(data_dir, capsys):
    for name in (noc.FRENCH.structure_file, noc.FRENCH.elements_file):
        (data_dir / name).unlink()
    assert main(["search", "nurse", "--data", str(data_dir)]) == EXIT_ERROR
    assert "(fr) not found" in capsys.readouterr().err
    assert main(["search", "programmer", "--data", str(data_dir), "--languages", "en"]) == EXIT_OK


def test_k_must_be_positive(capsys):
    with pytest.raises(SystemExit):
        main(["search", "nurse", "-k", "0"])
    assert "must be at least 1" in capsys.readouterr().err


def test_benchmark_then_evaluate(data_dir, tmp_path, capsys):
    from test_benchmark import write_month

    jobbank = tmp_path / "jobbank"
    jobbank.mkdir()
    write_month(
        jobbank / "2026-10.csv",
        [
            ["data scientist", "Senior Machine Learning Engineer", "21211", "Ontario"],
            ["data scientist", "Senior Machine Learning Engineer", "21211", "Quebec"],
            ["web programmer", "Application Programmer", "21232", "Ontario"],
            ["kitchen helper", "Kitchen Helper", "65201", "Ontario"],
        ],
    )
    bench = tmp_path / "bench.csv"
    args = ["benchmark", "--jobbank", str(jobbank), "--data", str(data_dir), "--out", str(bench)]
    assert main(args) == EXIT_OK
    out = capsys.readouterr().out
    assert "Read 4 postings with 3 distinct employer titles from 1 files" in out
    assert "Wrote 3 cases" in out

    tech = tmp_path / "tech.csv"
    assert main([*args[:-1], str(tech), "--tech"]) == EXIT_OK
    assert "Wrote 2 cases" in capsys.readouterr().out

    dev = tmp_path / "dev.csv"
    assert main([*args[:-1], str(dev), "--seed", "1", "--exclude", str(tech)]) == EXIT_OK
    assert "Left out 2 titles of 1 other benchmarks" in capsys.readouterr().out
    assert [case.title for case in read_cases(dev)] == ["kitchen helper"]

    report = tmp_path / "scores.json"
    code = main(
        ["evaluate", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    )
    assert code == EXIT_OK
    table = capsys.readouterr().out
    assert table.splitlines()[0].split() == [
        "subset",
        "cases",
        "hit@1",
        "hit@5",
        "mrr@10",
        "minor@1",
    ]
    assert table.splitlines()[1].split()[:3] == ["all", "3", "1.000"]
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["retriever"] == "bm25" and saved["tech"]["cases"] == 2
    assert saved["languages"] == ["en", "fr"]

    args = ["evaluate", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    assert main([*args, "--languages", "en"]) == EXIT_OK
    assert json.loads(report.read_text(encoding="utf-8"))["languages"] == ["en"]


def test_benchmark_from_chosen_months(data_dir, tmp_path, capsys):
    from test_benchmark import write_month

    jobbank = tmp_path / "jobbank"
    jobbank.mkdir()
    write_month(jobbank / "2026-10.csv", [["kitchen helper", "Kitchen Helper", "65201", "Ontario"]])
    write_month(
        jobbank / "2026-11.csv", [["data scientist", "Data Scientist II", "21211", "Ontario"]]
    )
    bench = tmp_path / "bench.csv"
    args = ["benchmark", "--jobbank", str(jobbank), "--data", str(data_dir), "--out", str(bench)]
    assert main([*args, "--months", "2026-11"]) == EXIT_OK
    assert "Read 1 postings with 1 distinct employer titles from 1 files" in capsys.readouterr().out
    assert [case.title for case in read_cases(bench)] == ["data scientist ii"]

    assert main([*args, "--months", "2026-12"]) == EXIT_ERROR
    assert "No file for 2026-12" in capsys.readouterr().err


def test_benchmark_without_files_is_an_error(data_dir, tmp_path, capsys):
    empty = tmp_path / "no-files"
    empty.mkdir()
    args = ["benchmark", "--jobbank", str(empty), "--data", str(data_dir), "--out", "x.csv"]
    assert main(args) == EXIT_ERROR
    assert "No CSV files" in capsys.readouterr().err


def test_evaluate_with_an_empty_benchmark_is_an_error(data_dir, tmp_path, capsys):
    empty = tmp_path / "empty.csv"
    empty.write_text("title,code,postings,agreement,in_noc_examples", encoding="utf-8")
    assert main(["evaluate", "--benchmark", str(empty), "--data", str(data_dir)]) == EXIT_ERROR
    assert "No cases" in capsys.readouterr().err


@pytest.fixture
def fake_model(monkeypatch, word_encoder):
    """Replace the embedding model with the test encoder, recording the model name asked for."""
    asked = []

    def make_encoder(model):
        asked.append(model)
        return word_encoder

    monkeypatch.setattr(cli, "make_encoder", make_encoder)
    return asked


def test_dense_search_caches_embeddings_in_the_data_folder(data_dir, fake_model, capsys):
    args = ["search", "staff", "--data", str(data_dir), "-k", "1", "--retriever", "dense"]
    assert main(args) == EXIT_OK
    assert capsys.readouterr().out.startswith("1. 65201 Food counter attendants")
    assert fake_model == [cli.DEFAULT_MODEL]
    assert len(list((data_dir / "embeddings").glob("*.npy"))) == 1


def test_hybrid_search_uses_both_retrievers(data_dir, fake_model, tmp_path, capsys):
    cache = tmp_path / "cache"
    args = ["search", "staff", "--data", str(data_dir), "-k", "1", "--json"]
    assert main([*args, "--retriever", "hybrid", "--cache", str(cache), "--model", "m"]) == 0
    (result,) = json.loads(capsys.readouterr().out)
    assert result["code"] == "65201"
    assert fake_model == ["m"] and list(cache.glob("*.npy"))
    assert main(args) == EXIT_OK  # BM25 alone finds nothing for "staff"
    assert json.loads(capsys.readouterr().out) == []


def test_evaluate_records_the_retriever_and_model(
    data_dir, fake_model, word_encoder, tmp_path, capsys
):
    bench = tmp_path / "bench.csv"
    bench.write_text(
        "title,code,postings,agreement,in_noc_examples\nkitchen staff,65201,3,1.0,0\n",
        encoding="utf-8",
    )
    report = tmp_path / "scores.json"
    args = ["evaluate", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    assert main([*args, "--retriever", "hybrid"]) == EXIT_OK
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert (saved["retriever"], saved["model"], saved["rrf_k"]) == ("hybrid", cli.DEFAULT_MODEL, 60)
    assert saved["all"]["hit_at_1"] == 1.0
    assert word_encoder.query_calls == 1  # titles encoded in one batch before searching
    assert main([*args, "--retriever", "dense"]) == EXIT_OK
    assert "rrf_k" not in json.loads(report.read_text(encoding="utf-8"))
    assert main(args) == EXIT_OK
    assert "model" not in json.loads(report.read_text(encoding="utf-8"))


def test_default_model_matches_the_dense_module():
    from nocrag.dense import DEFAULT_MODEL

    assert cli.DEFAULT_MODEL == DEFAULT_MODEL


def test_missing_embedding_library_is_reported(data_dir, monkeypatch, capsys):
    def make_encoder(model):
        raise ImportError("Dense retrieval needs sentence-transformers")

    monkeypatch.setattr(cli, "make_encoder", make_encoder)
    args = ["search", "nurse", "--data", str(data_dir), "--retriever", "dense"]
    assert main(args) == EXIT_ERROR
    assert "needs sentence-transformers" in capsys.readouterr().err


def test_compare_reports_both_retrievers_and_the_test(data_dir, fake_model, tmp_path, capsys):
    bench = tmp_path / "bench.csv"
    bench.write_text(
        "title,code,postings,agreement,in_noc_examples\n"
        "kitchen staff,65201,3,1.0,0\nstaff,65201,1,1.0,0\napplication programmer,21232,2,1.0,1\n",
        encoding="utf-8",
    )
    report = tmp_path / "compare.json"
    args = ["compare", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    assert main(args) == EXIT_OK
    out = capsys.readouterr().out
    assert "Right only with bm25: 0; only with hybrid multilingual-e5-small w=0.5: 1;" in out
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert (saved["baseline"], saved["candidate"], saved["cases"]) == ("bm25", "hybrid", 3)
    assert saved["model"] == cli.DEFAULT_MODEL
    assert main([*args, "--candidate", "bm25"]) == EXIT_OK
    assert "model" not in json.loads(report.read_text(encoding="utf-8"))
    empty = tmp_path / "empty.csv"
    empty.write_text("title,code,postings,agreement,in_noc_examples\n", encoding="utf-8")
    assert main(["compare", "--benchmark", str(empty), "--data", str(data_dir)]) == EXIT_ERROR


def test_tune_chooses_a_weight_and_hybrid_uses_it(data_dir, fake_model, tmp_path, capsys):
    bench = tmp_path / "dev.csv"
    bench.write_text(
        "title,code,postings,agreement,in_noc_examples\n"
        "kitchen staff,65201,3,1.0,0\napplication programmer,21232,2,1.0,1\n",
        encoding="utf-8",
    )
    report = tmp_path / "tune.json"
    args = ["tune", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    assert main(args) == EXIT_OK
    out = capsys.readouterr().out
    assert out.splitlines()[0].split() == ["bm25", "weight", "hit@1", "hit@5", "mrr@10"]
    assert "<- chosen" in out and "Best BM25 weight:" in out
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert [row["bm25_weight"] for row in saved["by_weight"]][::5] == [0.0, 0.5, 1.0]
    assert 0 <= saved["best_bm25_weight"] <= 1 and saved["model"] == cli.DEFAULT_MODEL

    scores = tmp_path / "scores.json"
    evaluate = [
        "evaluate",
        "--benchmark",
        str(bench),
        "--data",
        str(data_dir),
        "--out",
        str(scores),
    ]
    assert main([*evaluate, "--retriever", "hybrid", "--bm25-weight", "0.7"]) == EXIT_OK
    assert json.loads(scores.read_text(encoding="utf-8"))["bm25_weight"] == 0.7
    with pytest.raises(SystemExit):
        main([*evaluate, "--bm25-weight", "1.5"])


def test_compare_two_models_or_weights(data_dir, fake_model, tmp_path, capsys):
    bench = tmp_path / "bench.csv"
    bench.write_text(
        "title,code,postings,agreement,in_noc_examples\nkitchen staff,65201,3,1.0,0\n",
        encoding="utf-8",
    )
    report = tmp_path / "compare.json"
    args = ["compare", "--benchmark", str(bench), "--data", str(data_dir), "--out", str(report)]
    pair = ["--baseline", "hybrid", "--candidate", "hybrid"]
    assert main([*args, *pair, "--candidate-model", "big", "--candidate-bm25-weight", "0.9"]) == 0
    out = capsys.readouterr().out
    assert "hybrid multilingual-e5-small w=0.5 hit@1" in out and "hybrid big w=0.9 hit@1" in out
    assert fake_model == [cli.DEFAULT_MODEL, "big"]
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert (saved["candidate_model"], saved["candidate_bm25_weight"]) == ("big", 0.9)
    assert main([*args, *pair]) == EXIT_OK
    assert "(baseline)" in capsys.readouterr().out
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert "candidate_model" not in saved and "candidate_bm25_weight" not in saved


ASK = ["ask", "What do software programmers need to study?", "-k", "1", "--languages", "en"]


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
def fake_claude(monkeypatch):
    """Replace the API call; the list collects the requests and the reply can be swapped."""
    sent = []
    state = {"reply": _reply()}

    def ask_claude(request):
        sent.append(request)
        return state["reply"]

    monkeypatch.setattr(cli, "ask_claude", ask_claude)
    return sent, state


def test_ask_dry_run_prints_the_request_without_calling_the_api(data_dir, fake_claude, capsys):
    assert main([*ASK, "--data", str(data_dir), "--dry-run"]) == EXIT_OK
    request = json.loads(capsys.readouterr().out)
    assert fake_claude[0] == []
    *results, question = request["messages"][0]["content"]
    assert [block["source"] for block in results] == [
        "noc-2021/21232/overview/en",
        "noc-2021/21232/duties/en",
        "noc-2021/21232/requirements/en",
    ]
    assert question["text"] == "What do software programmers need to study?"


def test_ask_prints_the_cited_answer(data_dir, fake_claude, capsys):
    args = [*ASK, "--data", str(data_dir), "--effort", "medium"]
    assert main(args) == EXIT_OK
    out = capsys.readouterr().out
    assert out.startswith("They usually need a bachelor's degree in computer science.[1]\n")
    assert "[1] NOC 21232 Software developers and programmers: Employment requirements" in out
    assert "70% of the answer is cited; 3 passages from 1 occupations, claude-opus-5-5." in out
    (request,) = fake_claude[0]
    assert request["output_config"] == {"effort": "medium"}


def test_ask_json_output(data_dir, fake_claude, capsys):
    assert main([*ASK, "--data", str(data_dir), "--json"]) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["answer"] == "They usually need a bachelor's degree in computer science."
    assert result["citations"][0]["source"] == "noc-2021/21232/requirements/en"
    assert result["problems"] == [] and result["coverage"] == 0.7


def test_ask_fails_when_a_citation_cannot_be_traced(data_dir, fake_claude, capsys):
    fake_claude[1]["reply"] = _reply(cited_source="noc-2021/99999/duties/en")
    assert main([*ASK, "--data", str(data_dir)]) == EXIT_ERROR
    assert "99999/duties/en was not among the passages sent" in capsys.readouterr().err


def test_ask_reports_a_refusal(data_dir, fake_claude, capsys):
    fake_claude[1]["reply"] = _reply(stop_reason="refusal")
    assert main([*ASK, "--data", str(data_dir)]) == EXIT_ERROR
    assert "declined to answer" in capsys.readouterr().err


def test_context_reports_recall_at_each_k_and_the_misses(data_dir, tmp_path, capsys):
    questions = tmp_path / "questions.csv"
    questions.write_text(
        "question,code,section,language\n"
        "What do machine learning engineers do?,21211,duties,en\n"
        "What do kitchen helpers do?,21232,duties,en\n",
        encoding="utf-8",
    )
    report = tmp_path / "context.json"
    args = ["context", "--questions", str(questions), "--data", str(data_dir), "-k", "2"]
    assert main([*args, "--out", str(report)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Context recall over 2 questions, bm25:" in out
    assert "  k=2: 0.500 (1/2)  <- sent by ask" in out
    assert "What do kitchen helpers do?  expected 21232, got 65201" in out
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["recall"] == {"1": 0.5, "2": 0.5, "5": 0.5} and saved["k"] == 2
    assert saved["misses"][0]["code"] == "21232"
    assert "Answering passage sent (its occupation and section), by context:" in out
    contexts = {option["name"]: option for option in saved["contexts"]}
    whole = contexts["every passage of the top 2 occupations (sent by ask)"]
    assert whole["questions"] == 2 and whole["answered"] == 1  # the ML engineer's duties
    assert whole["mean_characters"] > contexts["top 2 passages"]["mean_characters"]


def test_ask_without_credentials_says_how_to_sign_in(data_dir, monkeypatch, capsys):
    anthropic = pytest.importorskip("anthropic")

    class NoCredentials:
        def __init__(self):
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

        def create(self, **request):
            raise TypeError('"Could not resolve authentication method. Expected one of api_key"')

    monkeypatch.setattr(anthropic, "Anthropic", NoCredentials)
    assert main([*ASK, "--data", str(data_dir)]) == EXIT_ERROR
    assert "ant auth login" in capsys.readouterr().err


def test_ask_without_the_anthropic_package_explains_the_extra(data_dir, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "anthropic", None)
    assert main([*ASK, "--data", str(data_dir)]) == EXIT_ERROR
    assert '"answers" extra' in capsys.readouterr().err


def test_holm_adjusts_compare_results_together(tmp_path, capsys):
    paths = []
    for name, p_value, base, cand in [
        ("a", 0.01, 0.40, 0.45),
        ("b", 0.04, 0.30, 0.32),
        ("c", 0.03, 0.5, 0.4),
    ]:
        path = tmp_path / f"{name}.json"
        report = {
            "benchmark": "benchmarks/x.csv",
            "baseline_hit_at_1": base,
            "candidate_hit_at_1": cand,
            "only_baseline": 1,
            "only_candidate": 2,
            "p_value": p_value,
        }
        path.write_text(json.dumps(report), encoding="utf-8")
        paths.append(str(path))
    out = tmp_path / "holm.json"
    assert main(["holm", *paths, "--out", str(out)]) == EXIT_OK
    printed = capsys.readouterr().out
    assert "1 of 3 candidates better at alpha = 0.05 over all 3 tests" in printed
    rows = json.loads(out.read_text(encoding="utf-8"))["comparisons"]
    assert [row["holm_p_value"] for row in rows] == pytest.approx([0.03, 0.06, 0.06])
    # c is significant before correction but its candidate is worse, so it never counts.
    assert [row["candidate_better"] for row in rows] == [True, False, False]

    assert main(["holm", paths[0], paths[0]]) == EXIT_ERROR
    assert "given once" in capsys.readouterr().err
    (tmp_path / "scores.json").write_text(json.dumps({"all": {}}), encoding="utf-8")
    assert main(["holm", str(tmp_path / "scores.json")]) == EXIT_ERROR
    assert "not a compare result" in capsys.readouterr().err
