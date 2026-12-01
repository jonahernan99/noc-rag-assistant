"""Command-line interface: ``nocrag download``, ``search``, ``benchmark`` and ``evaluate``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from nocrag import noc
from nocrag.benchmark import TECH_CODES, build_cases, read_cases, read_jobbank, write_cases
from nocrag.bm25 import BM25Index, rank_occupations
from nocrag.chunks import build_chunks
from nocrag.evaluate import as_dict, bm25_retriever, evaluate

EXIT_OK = 0
EXIT_ERROR = 2
DEFAULT_DATA = Path("data")
LANGUAGES = tuple(noc.SCHEMAS)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _add_languages(command: argparse.ArgumentParser, help_text: str) -> None:
    command.add_argument(
        "--languages",
        nargs="+",
        choices=LANGUAGES,
        default=list(LANGUAGES),
        help=f"{help_text} (default: en fr)",
    )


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

    score = commands.add_parser("evaluate", help="Score retrieval on a benchmark")
    score.add_argument("--benchmark", type=Path, required=True, help="Benchmark CSV")
    score.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder with the NOC CSVs")
    score.add_argument("--out", type=Path, help="Write the scores as JSON")
    _add_languages(score, "NOC languages to index")
    return parser


def load_occupations(data: Path, languages: Sequence[str]) -> dict[str, dict[str, noc.Occupation]]:
    """Occupations by language, then by code, for each requested language."""
    return {language: noc.load_language(data, language) for language in dict.fromkeys(languages)}


def load_index(
    data: Path, languages: Sequence[str] = ("en",)
) -> tuple[dict[str, noc.Occupation], BM25Index]:
    """Occupations of the first language, and one index over every language's passages."""
    by_language = load_occupations(data, languages)
    chunks = [
        chunk
        for occupations in by_language.values()
        for chunk in build_chunks(occupations.values())
    ]
    return next(iter(by_language.values())), BM25Index(chunks)


def _snippet(text: str, width: int = 160) -> str:
    return text if len(text) <= width else text[: width - 3].rsplit(" ", 1)[0] + "..."


def _run_download(args: argparse.Namespace) -> int:
    for language in dict.fromkeys(args.languages):
        for path in noc.download(args.data, overwrite=args.overwrite, schema=noc.SCHEMAS[language]):
            print(path)
    return EXIT_OK


def _run_search(args: argparse.Namespace) -> int:
    occupations, index = load_index(args.data, args.languages)
    # Search many passages so each occupation is ranked by its best one.
    ranked = rank_occupations(index.search(args.query, k=50 * args.k), k=args.k)
    if args.json:
        results = [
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
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return EXIT_OK
    if not ranked:
        print("No occupation shares a term with the query.")
    for position, hit in enumerate(ranked, start=1):
        teer = occupations[hit.code].teer
        print(f"{position}. {hit.code} {hit.title} (TEER {teer}, score {hit.score:.2f})")
        print(f"   [{hit.best.section}, {hit.best.language}] {_snippet(hit.best.text)}")
    return EXIT_OK


def _run_benchmark(args: argparse.Namespace) -> int:
    files = sorted(args.jobbank.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {args.jobbank}")
    by_language = load_occupations(args.data, LANGUAGES)
    examples = [
        example
        for occupations in by_language.values()
        for occupation in occupations.values()
        for example in occupation.examples
    ]
    counts = read_jobbank(files)
    cases = build_cases(
        counts,
        by_language["en"],
        sample=args.sample,
        seed=args.seed,
        codes=TECH_CODES if args.tech else None,
        examples=examples,
    )
    write_cases(cases, args.out)
    titles = len({title for title, _ in counts})
    print(f"Read {sum(counts.values()):,} postings with {titles:,} distinct employer titles")
    print(f"Wrote {len(cases):,} cases to {args.out}")
    return EXIT_OK


def _run_evaluate(args: argparse.Namespace) -> int:
    cases = read_cases(args.benchmark)
    if not cases:
        raise ValueError(f"No cases in {args.benchmark}")
    languages = list(dict.fromkeys(args.languages))
    _, index = load_index(args.data, languages)
    results = evaluate(cases, bm25_retriever(index))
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
            "retriever": "bm25",
            "languages": languages,
            **as_dict(results),
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "download": _run_download,
        "search": _run_search,
        "benchmark": _run_benchmark,
        "evaluate": _run_evaluate,
    }
    try:
        return handlers[args.command](args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
