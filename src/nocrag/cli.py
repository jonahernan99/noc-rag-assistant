"""The ``nocrag`` commands: download, search, benchmark, evaluate, compare, holm, tune and ask.

``search`` and ``evaluate`` take ``--retriever bm25|dense|hybrid``. BM25 needs
nothing beyond the standard library; dense and hybrid load an embedding model
(the ``embeddings`` extra) and cache passage embeddings under the data folder.
``--bm25-weight`` sets how much the hybrid trusts BM25 against embeddings;
``tune`` chooses it on a development benchmark. ``--rerank`` reorders the
first stage's best occupations with a cross-encoder; ``tune --rerank`` chooses
how much its order counts. ``--titles`` adds a search over the NOC's example job
titles, one entry each, to the fusion; ``tune --titles`` chooses its weight.
``ask`` sends the retrieved passages to Claude (the ``answers`` extra) and
prints an answer with citations; ``--dry-run`` prints the request without
calling the API. ``holm`` corrects the p-values of several ``compare`` results
for being tested together.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from nocrag import answer, noc
from nocrag.benchmark import TECH_CODES, build_cases, read_cases, read_jobbank, write_cases
from nocrag.bm25 import BM25Index, OccupationHit
from nocrag.chunks import Chunk, build_chunks
from nocrag.evaluate import as_dict, codes, compare, evaluate, holm
from nocrag.questions import compare_contexts, context_recall, read_questions
from nocrag.rerank import (
    DEFAULT_DEPTH,
    DEFAULT_LANGUAGES,
    DEFAULT_RERANK_WEIGHT,
    DEFAULT_RERANKER,
    LANGUAGE_MODES,
)
from nocrag.retrievers import RRF_K, Searcher, hybrid_searcher, index_searcher
from nocrag.titles import title_entries, title_searcher
from nocrag.tuning import DEFAULT_BM25_WEIGHT, tune_bm25_weight, tune_fusion_weight

EXIT_OK = 0
EXIT_ERROR = 2
DEFAULT_DATA = Path("data")
LANGUAGES = tuple(noc.SCHEMAS)
RETRIEVERS = ("bm25", "dense", "hybrid")
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
#: Weight of the example-title search against the passages when --titles is on.
DEFAULT_TITLES_WEIGHT = 0.5


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _weight(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number


def _add_languages(command: argparse.ArgumentParser, help_text: str) -> None:
    command.add_argument(
        "--languages",
        nargs="+",
        choices=LANGUAGES,
        default=list(LANGUAGES),
        help=f"{help_text} (default: en fr)",
    )


def _add_retriever(command: argparse.ArgumentParser, *, choose: bool = True) -> None:
    if choose:
        command.add_argument(
            "--retriever",
            choices=RETRIEVERS,
            default="bm25",
            help="bm25 (keywords, no model), dense (embeddings) or hybrid (both fused; "
            "default: bm25)",
        )
    command.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Embedding model for dense and hybrid retrieval (default: {DEFAULT_MODEL})",
    )
    command.add_argument(
        "--cache",
        type=Path,
        help="Folder for cached passage embeddings (default: <data>/embeddings)",
    )
    command.add_argument(
        "--bm25-weight",
        type=_weight,
        default=DEFAULT_BM25_WEIGHT,
        help="Hybrid only: weight of BM25 in the fusion, embeddings get the rest "
        f"(default: {DEFAULT_BM25_WEIGHT}, plain RRF)",
    )
    if choose:
        command.add_argument(
            "--titles",
            action="store_true",
            help="Also search the NOC's example job titles one by one, with the same retriever, "
            "and fuse that ranking with the passages'",
        )
    command.add_argument(
        "--titles-weight",
        type=_weight,
        default=DEFAULT_TITLES_WEIGHT,
        help="Weight of the example-title search in the fusion, passages get the rest "
        f"(default: {DEFAULT_TITLES_WEIGHT})",
    )


def _add_rerank_settings(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--reranker",
        default=DEFAULT_RERANKER,
        help=f"Cross-encoder used by reranking (default: {DEFAULT_RERANKER})",
    )
    command.add_argument(
        "--rerank-depth",
        type=_positive_int,
        default=DEFAULT_DEPTH,
        help=f"First-stage occupations the reranker reorders (default: {DEFAULT_DEPTH})",
    )
    command.add_argument(
        "--rerank-weight",
        type=_weight,
        default=DEFAULT_RERANK_WEIGHT,
        help="Weight of the reranker's order against the first stage's "
        f"(default: {DEFAULT_RERANK_WEIGHT}, the reranker's order)",
    )
    command.add_argument(
        "--rerank-languages",
        choices=LANGUAGE_MODES,
        default=DEFAULT_LANGUAGES,
        help="Score the overview in the query's language only (match) or in every language, "
        f"keeping the best (all; default: {DEFAULT_LANGUAGES})",
    )


def _add_rerank(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--rerank",
        action="store_true",
        help="Rerank the first stage's best occupations with a cross-encoder",
    )
    _add_rerank_settings(command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nocrag", description="Question answering over the NOC 2021 classification."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Download the NOC 2021 CSV files")
    download.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Output folder")
    download.add_argument("--overwrite", action="store_true", help="Download existing files again")
    _add_languages(download, "Languages to download")

    search = commands.add_parser("search", help="Find the occupations that match a query")
    search.add_argument("query", help="A job title or a question, in quotes")
    search.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder with the CSVs")
    search.add_argument("-k", type=_positive_int, default=5, help="Occupations to show")
    search.add_argument("--json", action="store_true", help="Print JSON instead of text")
    _add_languages(search, "NOC languages to index")
    _add_retriever(search)
    _add_rerank(search)

    bench = commands.add_parser(
        "benchmark", help="Build a benchmark from employer titles in Job Bank postings"
    )
    bench.add_argument(
        "--jobbank", type=Path, required=True, help="Folder of Job Bank monthly CSV files"
    )
    bench.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder with the NOC CSVs")
    bench.add_argument("--out", type=Path, required=True, help="Benchmark CSV to write")
    bench.add_argument("--sample", type=_positive_int, default=2000, help="Titles to sample")
    bench.add_argument("--seed", type=int, default=0, help="Sampling seed")
    bench.add_argument("--tech", action="store_true", help="Only tech occupations")
    bench.add_argument(
        "--months",
        nargs="+",
        default=None,
        metavar="YYYY-MM",
        help="Only these monthly files of --jobbank, such as 2026-11 (default: every CSV file)",
    )
    bench.add_argument(
        "--exclude",
        type=Path,
        nargs="+",
        default=[],
        metavar="BENCHMARK",
        help="Leave out the titles of these benchmark CSVs (to draw a separate tuning sample)",
    )

    score = commands.add_parser("evaluate", help="Score retrieval on a benchmark")
    score.add_argument("--benchmark", type=Path, required=True, help="Benchmark CSV")
    score.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder with the NOC CSVs")
    score.add_argument("--out", type=Path, help="Write the scores as JSON")
    _add_languages(score, "NOC languages to index")
    _add_retriever(score)
    _add_rerank(score)

    pair = commands.add_parser(
        "compare", help="Test whether two retrievers differ in hit@1 on a benchmark"
    )
    pair.add_argument("--benchmark", type=Path, required=True, help="Benchmark CSV")
    pair.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder with the NOC CSVs")
    pair.add_argument("--baseline", choices=RETRIEVERS, default="bm25", help="(default: bm25)")
    pair.add_argument("--candidate", choices=RETRIEVERS, default="hybrid", help="(default: hybrid)")
    pair.add_argument(
        "--candidate-model",
        help="Embedding model of the candidate, to compare two models (default: --model)",
    )
    pair.add_argument(
        "--candidate-bm25-weight",
        type=_weight,
        help="BM25 weight of a hybrid candidate (default: --bm25-weight)",
    )
    pair.add_argument(
        "--baseline-titles",
        action="store_true",
        help="Add the example-title search to the baseline (weight: --titles-weight)",
    )
    pair.add_argument(
        "--candidate-titles",
        action="store_true",
        help="Add the example-title search to the candidate (weight: --titles-weight)",
    )
    pair.add_argument(
        "--candidate-rerank",
        action="store_true",
        help="Rerank the candidate's best occupations with a cross-encoder",
    )
    pair.add_argument("--out", type=Path, help="Write the comparison as JSON")
    _add_languages(pair, "NOC languages to index")
    _add_retriever(pair, choose=False)
    _add_rerank_settings(pair)

    family = commands.add_parser(
        "holm", help="Correct the p-values of several compare results tested together (Holm)"
    )
    family.add_argument(
        "comparisons", type=Path, nargs="+", metavar="COMPARISON", help="compare --out JSON files"
    )
    family.add_argument(
        "--alpha", type=_weight, default=0.05, help="Level for every test together (default: 0.05)"
    )
    family.add_argument("--out", type=Path, help="Write the adjusted p-values as JSON")

    tune = commands.add_parser(
        "tune", help="Choose the hybrid's BM25 weight on a development benchmark"
    )
    tune.add_argument("--benchmark", type=Path, required=True, help="Development benchmark CSV")
    tune.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder with the NOC CSVs")
    tune.add_argument("--out", type=Path, help="Write the scores per weight as JSON")
    tune.add_argument(
        "--rerank",
        action="store_true",
        help="Choose the reranker's weight on top of --first-stage instead of the BM25 weight",
    )
    tune.add_argument(
        "--titles",
        action="store_true",
        help="Choose the weight of the example-title search against --first-stage's passages "
        "instead of the BM25 weight",
    )
    tune.add_argument(
        "--first-stage",
        choices=RETRIEVERS,
        default="hybrid",
        help="With --rerank or --titles: the retriever whose occupations are reranked, or that "
        "searches passages and titles (default: hybrid)",
    )
    tune.add_argument(
        "--first-stage-titles",
        action="store_true",
        help="With --rerank: add the example-title search to the first stage, at --titles-weight",
    )
    _add_languages(tune, "NOC languages to index")
    _add_retriever(tune, choose=False)
    _add_rerank_settings(tune)

    ask = commands.add_parser(
        "ask", help="Answer a question from NOC passages, with citations (calls the Claude API)"
    )
    ask.add_argument("question", help="A question about occupations, in quotes")
    ask.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder with the NOC CSVs")
    ask.add_argument(
        "-k", type=_positive_int, default=3, help="Occupations whose passages Claude reads"
    )
    ask.add_argument(
        "--claude-model", default=answer.MODEL, help=f"Claude model (default: {answer.MODEL})"
    )
    ask.add_argument(
        "--effort",
        choices=answer.EFFORTS,
        default=answer.DEFAULT_EFFORT,
        help=f"How much Claude reasons before answering (default: {answer.DEFAULT_EFFORT})",
    )
    ask.add_argument(
        "--dry-run", action="store_true", help="Print the API request instead of sending it"
    )
    ask.add_argument("--json", action="store_true", help="Print JSON instead of text")
    _add_languages(ask, "NOC languages to index")
    _add_retriever(ask)

    serve = commands.add_parser(
        "serve", help="Serve search and cited answers over HTTP (needs the api extra)"
    )
    serve.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder with the NOC CSVs")
    serve.add_argument("--host", default="127.0.0.1", help="Address to listen on")
    serve.add_argument("--port", type=_positive_int, default=8000, help="Port (default: 8000)")
    serve.add_argument(
        "--claude-model", default=answer.MODEL, help=f"Claude model (default: {answer.MODEL})"
    )
    _add_languages(serve, "NOC languages to index")
    _add_retriever(serve)

    context = commands.add_parser(
        "context", help="Measure how often a question's occupation reaches Claude in ask"
    )
    context.add_argument("--questions", type=Path, required=True, help="Questions CSV")
    context.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder with the NOC CSVs")
    context.add_argument(
        "-k", type=_positive_int, default=3, help="Occupations sent to Claude (default: 3, as ask)"
    )
    context.add_argument("--out", type=Path, help="Write the recall and misses as JSON")
    _add_languages(context, "NOC languages to index")
    _add_retriever(context)
    return parser


def load_occupations(data: Path, languages: Sequence[str]) -> dict[str, dict[str, noc.Occupation]]:
    """Occupations by language, then by code, for each requested language."""
    return {language: noc.load_language(data, language) for language in dict.fromkeys(languages)}


def load_passages(
    data: Path, languages: Sequence[str] = ("en",)
) -> tuple[dict[str, noc.Occupation], list[Chunk]]:
    """Occupations of the first language, and every language's passages."""
    by_language = load_occupations(data, languages)
    chunks = [
        chunk
        for occupations in by_language.values()
        for chunk in build_chunks(occupations.values())
    ]
    return next(iter(by_language.values())), chunks


def load_titles(data: Path, languages: Sequence[str]) -> list[Chunk]:
    """Every language's example job titles, one entry each."""
    return [
        entry
        for occupations in load_occupations(data, languages).values()
        for entry in title_entries(occupations.values())
    ]


def load_index(
    data: Path, languages: Sequence[str] = ("en",)
) -> tuple[dict[str, noc.Occupation], BM25Index]:
    """Occupations of the first language, and one BM25 index over every language's passages."""
    occupations, chunks = load_passages(data, languages)
    return occupations, BM25Index(chunks)


def make_encoder(model: str):
    """The embedding model; imported here so BM25 needs neither numpy nor torch."""
    from nocrag.dense import E5Encoder

    return E5Encoder(model)


def make_scorer(model: str):
    """The cross-encoder; imported here so retrieval without reranking needs no model."""
    from nocrag.rerank import CrossEncoderScorer

    return CrossEncoderScorer(model)


def make_searcher(
    args: argparse.Namespace,
    chunks: Sequence[Chunk],
    queries: Sequence[str] = (),
    retriever: str | None = None,
    rerank: bool | None = None,
    titles: bool | None = None,
) -> Searcher:
    """The searcher named by ``retriever`` (default: ``--retriever``), with the example-title
    search if ``titles`` (default: ``--titles``), reranked if ``rerank`` (default: ``--rerank``).

    ``queries`` known in advance are batch-encoded, and batch-scored by the reranker.
    """
    retriever = retriever or args.retriever
    if titles is None:
        titles = getattr(args, "titles", False)
    first_stage = _first_stage(args, chunks, queries, retriever, titles=titles)
    if rerank is None:
        rerank = getattr(args, "rerank", False)
    if not rerank:
        return first_stage
    return _reranked(args, chunks, queries, first_stage, args.rerank_weight)


def _reranked(
    args: argparse.Namespace,
    chunks: Sequence[Chunk],
    queries: Sequence[str],
    first_stage: Searcher,
    weight: float,
) -> Searcher:
    from nocrag.rerank import Reranker, prime_reranker, rerank_searcher

    reranker = Reranker(
        make_scorer(args.reranker),
        chunks,
        cache_dir=args.data / "rerank",
        languages=args.rerank_languages,
    )
    if queries:
        prime_reranker(reranker, first_stage, queries, depth=args.rerank_depth)
    return rerank_searcher(first_stage, reranker, depth=args.rerank_depth, weight=weight)


def _first_stage(
    args: argparse.Namespace,
    chunks: Sequence[Chunk],
    queries: Sequence[str],
    retriever: str,
    *,
    titles: bool = False,
) -> Searcher:
    """Passages searched by ``retriever``, fused with the example-title search if ``titles``."""
    encoder = make_encoder(args.model) if retriever in ("dense", "hybrid") else None
    passages = _passage_searcher(args, chunks, queries, retriever, encoder)
    if not titles:
        return passages
    title_stage = _title_stage(args, chunks, queries, retriever, encoder)
    weight = args.titles_weight
    return hybrid_searcher([title_stage, passages], weights=(weight, 1 - weight))


def _title_stage(
    args: argparse.Namespace,
    chunks: Sequence[Chunk],
    queries: Sequence[str],
    retriever: str,
    encoder: Any = None,
) -> Searcher:
    """The example titles searched by ``retriever``; a hybrid fuses both searches equally."""
    entries = load_titles(args.data, list(dict.fromkeys(args.languages)))
    searchers = []
    if retriever in ("bm25", "hybrid"):
        searchers.append(title_searcher(BM25Index(entries), chunks))
    if retriever in ("dense", "hybrid"):
        searchers.append(title_searcher(_dense_index(args, entries, queries, encoder), chunks))
    # --bm25-weight was tuned for passages, not titles, so both title searches count alike.
    return searchers[0] if len(searchers) == 1 else hybrid_searcher(searchers)


def _passage_searcher(
    args: argparse.Namespace,
    chunks: Sequence[Chunk],
    queries: Sequence[str],
    retriever: str,
    encoder: Any = None,
) -> Searcher:
    searchers = []
    if retriever in ("bm25", "hybrid"):
        searchers.append(index_searcher(BM25Index(chunks)))
    if retriever in ("dense", "hybrid"):
        searchers.append(_dense_searcher(args, chunks, queries, encoder))
    if len(searchers) == 1:
        return searchers[0]
    weight = args.bm25_weight
    return hybrid_searcher(searchers, weights=(weight, 1 - weight))


def _passage_index(args: argparse.Namespace, chunks: Sequence[Chunk], queries: Sequence[str]):
    """The passage index behind ``--retriever``; None for the hybrid, which ranks
    occupations only."""
    if args.retriever == "bm25":
        return BM25Index(chunks)
    if args.retriever == "dense":
        from nocrag.dense import DenseIndex

        cache = args.cache if args.cache is not None else args.data / "embeddings"
        dense = DenseIndex.build(chunks, make_encoder(args.model), cache_dir=cache)
        dense.precompute_queries(queries)
        return dense
    return None


def _dense_index(
    args: argparse.Namespace, chunks: Sequence[Chunk], queries: Sequence[str], encoder: Any = None
):
    from nocrag.dense import DenseIndex

    cache = args.cache if args.cache is not None else args.data / "embeddings"
    encoder = encoder if encoder is not None else make_encoder(args.model)
    dense = DenseIndex.build(chunks, encoder, cache_dir=cache)
    dense.precompute_queries(queries)
    return dense


def _dense_searcher(
    args: argparse.Namespace, chunks: Sequence[Chunk], queries: Sequence[str], encoder: Any = None
):
    return index_searcher(_dense_index(args, chunks, queries, encoder))


def _snippet(text: str, width: int = 160) -> str:
    return text if len(text) <= width else text[: width - 3].rsplit(" ", 1)[0] + "..."


def _run_download(args: argparse.Namespace) -> int:
    for language in dict.fromkeys(args.languages):
        for path in noc.download(args.data, overwrite=args.overwrite, schema=noc.SCHEMAS[language]):
            print(path)
    return EXIT_OK


def search_results(
    ranked: Sequence[OccupationHit], occupations: dict[str, noc.Occupation]
) -> list[dict[str, Any]]:
    """Ranked occupations with the passage to cite, as ``search --json`` and the API return them."""
    return [
        {
            "code": hit.code,
            "title": hit.title,
            "teer": occupations[hit.code].teer,
            "score": round(hit.score, 4),
            "section": hit.best.section,
            "language": hit.best.language,
            "passage": hit.best.text,
        }
        for hit in ranked
    ]


def _run_search(args: argparse.Namespace) -> int:
    occupations, chunks = load_passages(args.data, args.languages)
    ranked = make_searcher(args, chunks)(args.query, args.k)
    if args.json:
        print(json.dumps(search_results(ranked, occupations), indent=2, ensure_ascii=False))
        return EXIT_OK
    if not ranked:
        print("No occupation shares a term with the query.")
    for position, hit in enumerate(ranked, start=1):
        teer = occupations[hit.code].teer
        print(f"{position}. {hit.code} {hit.title} (TEER {teer}, score {hit.score:.4g})")
        print(f"   [{hit.best.section}, {hit.best.language}] {_snippet(hit.best.text)}")
    return EXIT_OK


def _run_benchmark(args: argparse.Namespace) -> int:
    files = sorted(args.jobbank.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {args.jobbank}")
    if args.months is not None:
        by_month = {path.stem: path for path in files}
        missing = [month for month in args.months if month not in by_month]
        if missing:
            raise FileNotFoundError(f"No file for {', '.join(missing)} in {args.jobbank}")
        files = [by_month[month] for month in sorted(set(args.months))]
    by_language = load_occupations(args.data, LANGUAGES)
    examples = [
        example
        for occupations in by_language.values()
        for occupation in occupations.values()
        for example in occupation.examples
    ]
    counts = read_jobbank(files)
    excluded = [case.title for path in args.exclude for case in read_cases(path)]
    cases = build_cases(
        counts,
        by_language["en"],
        sample=args.sample,
        seed=args.seed,
        codes=TECH_CODES if args.tech else None,
        examples=examples,
        exclude=excluded,
    )
    write_cases(cases, args.out)
    titles = len({title for title, _ in counts})
    print(
        f"Read {sum(counts.values()):,} postings with {titles:,} distinct employer titles "
        f"from {len(files)} files"
    )
    if excluded:
        print(f"Left out {len(set(excluded)):,} titles of {len(args.exclude)} other benchmarks")
    print(f"Wrote {len(cases):,} cases to {args.out}")
    return EXIT_OK


def _run_evaluate(args: argparse.Namespace) -> int:
    cases = read_cases(args.benchmark)
    if not cases:
        raise ValueError(f"No cases in {args.benchmark}")
    languages = list(dict.fromkeys(args.languages))
    _, chunks = load_passages(args.data, languages)
    searcher = make_searcher(args, chunks, queries=[case.title for case in cases])
    results = evaluate(cases, codes(searcher))
    print(f"{'subset':<16} {'cases':>6} {'hit@1':>7} {'hit@5':>7} {'mrr@10':>7} {'minor@1':>8}")
    for name, s in results.items():
        print(
            f"{name:<16} {s.cases:>6} {s.hit_at_1:>7.3f} {s.hit_at_5:>7.3f} "
            f"{s.mrr_at_10:>7.3f} {s.minor_group_at_1:>8.3f}"
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "benchmark": args.benchmark.as_posix(),
            "retriever": args.retriever,
            **({"model": args.model} if args.retriever != "bm25" else {}),
            **(
                {"rrf_k": RRF_K, "bm25_weight": args.bm25_weight}
                if args.retriever == "hybrid"
                else {}
            ),
            **({"titles_weight": args.titles_weight} if args.titles else {}),
            **(_rerank_settings(args) if args.rerank else {}),
            "languages": languages,
            **as_dict(results),
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return EXIT_OK


def _run_compare(args: argparse.Namespace) -> int:
    cases = read_cases(args.benchmark)
    if not cases:
        raise ValueError(f"No cases in {args.benchmark}")
    languages = list(dict.fromkeys(args.languages))
    _, chunks = load_passages(args.data, languages)
    titles = [case.title for case in cases]
    # The candidate may use another embedding model or BM25 weight than the baseline.
    settings = argparse.Namespace(**vars(args))
    if args.candidate_model is not None:
        settings.model = args.candidate_model
    if args.candidate_bm25_weight is not None:
        settings.bm25_weight = args.candidate_bm25_weight
    baseline = codes(
        make_searcher(
            args,
            chunks,
            titles,
            retriever=args.baseline,
            rerank=False,
            titles=args.baseline_titles,
        )
    )
    candidate = codes(
        make_searcher(
            settings,
            chunks,
            titles,
            retriever=args.candidate,
            rerank=args.candidate_rerank,
            titles=args.candidate_titles,
        )
    )
    result = compare(cases, baseline, candidate)
    first, second = _label(args, args.baseline), _label(settings, args.candidate)
    if args.baseline_titles:
        first += f" + titles w={args.titles_weight}"
    if args.candidate_titles:
        second += f" + titles w={args.titles_weight}"
    if args.candidate_rerank:
        second += f" + rerank w={args.rerank_weight}"
    if first == second:
        first, second = f"{first} (baseline)", f"{second} (candidate)"
    print(f"{first} hit@1 {result.baseline_hit_at_1:.3f}")
    print(f"{second} hit@1 {result.candidate_hit_at_1:.3f}")
    print(
        f"Right only with {first}: {result.only_baseline}; "
        f"only with {second}: {result.only_candidate}; "
        f"exact McNemar p = {result.p_value:.3g} ({result.cases} cases)"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        uses_model = {args.baseline, args.candidate} & {"dense", "hybrid"}
        report = {
            "benchmark": args.benchmark.as_posix(),
            "baseline": args.baseline,
            "candidate": args.candidate,
            **({"model": args.model} if uses_model else {}),
            **({"bm25_weight": args.bm25_weight} if "hybrid" in uses_model else {}),
            **(
                {"candidate_model": settings.model}
                if args.candidate in ("dense", "hybrid") and settings.model != args.model
                else {}
            ),
            **(
                {"candidate_bm25_weight": settings.bm25_weight}
                if args.candidate == "hybrid" and settings.bm25_weight != args.bm25_weight
                else {}
            ),
            **({"baseline_titles_weight": args.titles_weight} if args.baseline_titles else {}),
            **({"candidate_titles_weight": args.titles_weight} if args.candidate_titles else {}),
            **({"candidate_rerank": _rerank_settings(args)} if args.candidate_rerank else {}),
            "languages": languages,
            **asdict(result),
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return EXIT_OK


def _run_holm(args: argparse.Namespace) -> int:
    if len(set(args.comparisons)) != len(args.comparisons):
        raise ValueError("Each comparison file may be given once")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.comparisons]
    for path, report in zip(args.comparisons, reports, strict=True):
        if "p_value" not in report:
            raise ValueError(f"{path} is not a compare result (no p_value)")
    adjusted = holm([report["p_value"] for report in reports])
    rows = []
    for path, report, p_holm in zip(args.comparisons, reports, adjusted, strict=True):
        gain = report["candidate_hit_at_1"] - report["baseline_hit_at_1"]
        rows.append(
            {
                "comparison": path.as_posix(),
                "benchmark": report["benchmark"],
                "baseline_hit_at_1": report["baseline_hit_at_1"],
                "candidate_hit_at_1": report["candidate_hit_at_1"],
                "only_baseline": report["only_baseline"],
                "only_candidate": report["only_candidate"],
                "p_value": report["p_value"],
                "holm_p_value": p_holm,
                "candidate_better": gain > 0 and p_holm < args.alpha,
            }
        )
    width = max(len(path.stem) for path in args.comparisons)
    print(f"{'comparison':<{width}} {'hit@1':>13} {'p':>8} {'Holm p':>8}")
    for path, row in zip(args.comparisons, rows, strict=True):
        hits = f"{row['baseline_hit_at_1']:.3f} -> {row['candidate_hit_at_1']:.3f}"
        mark = "  candidate better" if row["candidate_better"] else ""
        print(
            f"{path.stem:<{width}} {hits:>13} {row['p_value']:>8.3g} "
            f"{row['holm_p_value']:>8.3g}{mark}"
        )
    better = sum(row["candidate_better"] for row in rows)
    print(
        f"{better} of {len(rows)} candidates better at alpha = {args.alpha} "
        f"over all {len(rows)} tests"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {"method": "holm", "alpha": args.alpha, "comparisons": rows}
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return EXIT_OK


def _label(settings: argparse.Namespace, retriever: str) -> str:
    """A retriever's name with the settings that tell two configurations apart."""
    if retriever == "bm25":
        return retriever
    model = settings.model.rsplit("/", 1)[-1]
    if retriever == "dense":
        return f"dense {model}"
    return f"hybrid {model} w={settings.bm25_weight}"


def _run_tune(args: argparse.Namespace) -> int:
    cases = read_cases(args.benchmark)
    if not cases:
        raise ValueError(f"No cases in {args.benchmark}")
    languages = list(dict.fromkeys(args.languages))
    _, chunks = load_passages(args.data, languages)
    titles = [case.title for case in cases]
    if args.rerank and args.titles:
        raise ValueError("tune chooses one weight at a time: give --rerank or --titles")
    if args.first_stage_titles and not args.rerank:
        raise ValueError("--first-stage-titles needs --rerank (use --titles-weight elsewhere)")
    if args.rerank:
        return _tune_rerank(args, cases, chunks, titles, languages)
    if args.titles:
        return _tune_titles(args, cases, chunks, titles, languages)
    bm25 = index_searcher(BM25Index(chunks))
    tuning = tune_bm25_weight(cases, bm25, _dense_searcher(args, chunks, titles))
    print(f"{'bm25 weight':>11} {'hit@1':>7} {'hit@5':>7} {'mrr@10':>7}")
    for weight, s in tuning.scores.items():
        mark = "  <- chosen" if weight == tuning.best_weight else ""
        print(f"{weight:>11.1f} {s.hit_at_1:>7.3f} {s.hit_at_5:>7.3f} {s.mrr_at_10:>7.3f}{mark}")
    print(f"Best BM25 weight: {tuning.best_weight} ({len(cases)} cases)")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "benchmark": args.benchmark.as_posix(),
            "model": args.model,
            "rrf_k": RRF_K,
            "languages": languages,
            "best_bm25_weight": tuning.best_weight,
            "by_weight": [
                {"bm25_weight": weight, **asdict(s)} for weight, s in tuning.scores.items()
            ],
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return EXIT_OK


def _rerank_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "reranker": args.reranker,
        "rerank_depth": args.rerank_depth,
        "rerank_weight": args.rerank_weight,
        "rerank_languages": args.rerank_languages,
    }


def _tune_rerank(
    args: argparse.Namespace,
    cases: Sequence[Any],
    chunks: Sequence[Chunk],
    titles: Sequence[str],
    languages: Sequence[str],
) -> int:
    """Choose the reranker's weight against the first stage's order on a development benchmark."""
    first_stage = make_searcher(
        args,
        chunks,
        titles,
        retriever=args.first_stage,
        rerank=False,
        titles=args.first_stage_titles,
    )
    reranked = _reranked(args, chunks, titles, first_stage, 1.0)
    tuning = tune_fusion_weight(cases, reranked, first_stage, prefer=DEFAULT_RERANK_WEIGHT)
    print(f"{'rerank weight':>13} {'hit@1':>7} {'hit@5':>7} {'mrr@10':>7}")
    for weight, s in tuning.scores.items():
        mark = "  <- chosen" if weight == tuning.best_weight else ""
        print(f"{weight:>13.1f} {s.hit_at_1:>7.3f} {s.hit_at_5:>7.3f} {s.mrr_at_10:>7.3f}{mark}")
    print(f"Best rerank weight: {tuning.best_weight} ({len(cases)} cases)")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        first = {"first_stage": args.first_stage}
        if args.first_stage != "bm25":
            first["model"] = args.model
        if args.first_stage == "hybrid":
            first.update(rrf_k=RRF_K, bm25_weight=args.bm25_weight)
        if args.first_stage_titles:
            first["titles_weight"] = args.titles_weight
        report = {
            "benchmark": args.benchmark.as_posix(),
            **first,
            "reranker": args.reranker,
            "rerank_depth": args.rerank_depth,
            "rerank_languages": args.rerank_languages,
            "languages": list(languages),
            "best_rerank_weight": tuning.best_weight,
            "by_weight": [
                {"rerank_weight": weight, **asdict(s)} for weight, s in tuning.scores.items()
            ],
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return EXIT_OK


def _tune_titles(
    args: argparse.Namespace,
    cases: Sequence[Any],
    chunks: Sequence[Chunk],
    titles: Sequence[str],
    languages: Sequence[str],
) -> int:
    """Choose the example-title search's weight against the passages on a development benchmark."""
    retriever = args.first_stage
    encoder = make_encoder(args.model) if retriever in ("dense", "hybrid") else None
    passages = _passage_searcher(args, chunks, titles, retriever, encoder)
    title_stage = _title_stage(args, chunks, titles, retriever, encoder)
    tuning = tune_fusion_weight(cases, title_stage, passages, prefer=DEFAULT_TITLES_WEIGHT)
    print(f"{'titles weight':>13} {'hit@1':>7} {'hit@5':>7} {'mrr@10':>7}")
    for weight, s in tuning.scores.items():
        mark = "  <- chosen" if weight == tuning.best_weight else ""
        print(f"{weight:>13.1f} {s.hit_at_1:>7.3f} {s.hit_at_5:>7.3f} {s.mrr_at_10:>7.3f}{mark}")
    print(f"Best titles weight: {tuning.best_weight} ({len(cases)} cases)")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        first = {"first_stage": retriever}
        if retriever != "bm25":
            first["model"] = args.model
        if retriever == "hybrid":
            first.update(rrf_k=RRF_K, bm25_weight=args.bm25_weight)
        report = {
            "benchmark": args.benchmark.as_posix(),
            **first,
            "languages": list(languages),
            "best_titles_weight": tuning.best_weight,
            "by_weight": [
                {"titles_weight": weight, **asdict(s)} for weight, s in tuning.scores.items()
            ],
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return EXIT_OK


class ClaudeError(RuntimeError):
    """The Claude API could not be reached or refused the request."""


def ask_claude(request: dict[str, Any]) -> Any:
    """Send one request to the Claude API.

    Credentials come from the environment: an ``ant auth login`` profile or
    ``ANTHROPIC_API_KEY``. The SDK already retries rate limits and server
    errors, so a failure here is final.
    """
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError(
            'nocrag ask needs the "answers" extra: pip install -e ".[answers]"'
        ) from exc
    try:
        return anthropic.Anthropic().beta.messages.create(**request)
    except anthropic.AuthenticationError as exc:
        raise ClaudeError(
            "the Claude API rejected the credentials; sign in with `ant auth login` "
            "or set ANTHROPIC_API_KEY"
        ) from exc
    except anthropic.APIStatusError as exc:
        raise ClaudeError(f"the Claude API returned {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise ClaudeError("could not reach the Claude API; check the connection") from exc
    except anthropic.AnthropicError as exc:
        raise ClaudeError(str(exc)) from exc
    except TypeError as exc:
        # With no credentials at all the SDK raises TypeError while building headers.
        if "authentication" not in str(exc):
            raise
        raise ClaudeError(
            "no Claude API credentials found; sign in with `ant auth login` "
            "or set ANTHROPIC_API_KEY"
        ) from exc


def _run_ask(args: argparse.Namespace) -> int:
    _, chunks = load_passages(args.data, args.languages)
    ranked = make_searcher(args, chunks, [args.question])(args.question, args.k)
    passages = answer.context_passages(ranked, chunks)
    request = answer.build_request(
        args.question, passages, model=args.claude_model, effort=args.effort
    )
    if args.dry_run:
        print(json.dumps(request, indent=2, ensure_ascii=False))
        return EXIT_OK
    reply = answer.parse_answer(ask_claude(request))
    if reply.stop_reason == "refusal":
        print("error: Claude declined to answer this question.", file=sys.stderr)
        return EXIT_ERROR
    problems = answer.citation_problems(reply, passages)
    if args.json:
        result = answer.as_json(args.question, reply, passages, problems)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(answer.render(reply))
        print(
            f"\n{reply.coverage:.0%} of the answer is cited; "
            f"{len(passages)} passages from {len(ranked)} occupations, {reply.model}."
        )
    if reply.stop_reason == "max_tokens":
        print("warning: the answer was cut off at the token limit.", file=sys.stderr)
    for problem in problems:
        print(f"warning: {problem}", file=sys.stderr)
    return EXIT_ERROR if problems else EXIT_OK


def build_app(args: argparse.Namespace):
    """The HTTP app for ``serve``: passages loaded, index built, answers on if anthropic is."""
    from nocrag.api import create_app

    occupations, chunks = load_passages(args.data, args.languages)
    answers = importlib.util.find_spec("anthropic") is not None
    label = _label(args, args.retriever)
    if args.titles:
        label += f" + titles w={args.titles_weight}"
    return create_app(
        occupations,
        chunks,
        make_searcher(args, chunks),
        ask=ask_claude if answers else None,
        model=args.claude_model,
        retriever=label,
    )


def _run_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        app = build_app(args)
    except ImportError as exc:
        if exc.name not in ("fastapi", "uvicorn", "pydantic"):
            raise
        raise ImportError('nocrag serve needs the "api" extra: pip install -e ".[api]"') from exc
    print(f"Serving on http://{args.host}:{args.port} (API docs at /docs)")
    uvicorn.run(app, host=args.host, port=args.port)
    return EXIT_OK


def _run_context(args: argparse.Namespace) -> int:
    questions = read_questions(args.questions)
    if not questions:
        raise ValueError(f"No questions in {args.questions}")
    languages = list(dict.fromkeys(args.languages))
    _, chunks = load_passages(args.data, languages)
    search = make_searcher(args, chunks, [question.text for question in questions])
    results = {k: context_recall(questions, search, k) for k in sorted({1, args.k, 5})}
    label = _label(args, args.retriever)
    print(f"Context recall over {len(questions)} questions, {label}:")
    for k, result in results.items():
        mark = "  <- sent by ask" if k == args.k else ""
        print(f"  k={k}: {result.recall:.3f} ({result.found}/{result.questions}){mark}")
    misses = results[args.k].misses
    if misses:
        print(f"Missed at k={args.k}:")
    for miss in misses:
        print(f"  {miss.question}  expected {miss.code}, got {' '.join(miss.retrieved)}")
    index = _passage_index(args, chunks, [question.text for question in questions])
    contexts = [] if index is None else compare_contexts(questions, search, index, chunks, args.k)
    if contexts:
        print("Answering passage sent (its occupation and section), by context:")
    for option in contexts:
        print(
            f"  {option.answered:>3}/{option.questions}  "
            f"{option.mean_characters:>8,.0f} characters  {option.name}"
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "questions": args.questions.as_posix(),
            "retriever": label,
            "languages": languages,
            "recall": {str(k): round(result.recall, 4) for k, result in results.items()},
            "k": args.k,
            "misses": [asdict(miss) for miss in misses],
            "contexts": [
                {**asdict(option), "mean_characters": round(option.mean_characters, 1)}
                for option in contexts
            ],
        }
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "download": _run_download,
        "search": _run_search,
        "benchmark": _run_benchmark,
        "evaluate": _run_evaluate,
        "compare": _run_compare,
        "holm": _run_holm,
        "tune": _run_tune,
        "ask": _run_ask,
        "context": _run_context,
        "serve": _run_serve,
    }
    try:
        return handlers[args.command](args)
    except (OSError, ValueError, ImportError, ClaudeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
