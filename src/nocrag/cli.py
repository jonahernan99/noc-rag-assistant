"""Command-line interface: ``nocrag download`` and ``nocrag search``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from nocrag import noc
from nocrag.bm25 import BM25Index, rank_occupations
from nocrag.chunks import build_chunks

EXIT_OK = 0
EXIT_ERROR = 2
DEFAULT_DATA = Path("data")


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nocrag", description="Question answering over the NOC 2021 classification."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Download the NOC 2021 CSV files")
    download.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Output folder")
    download.add_argument("--overwrite", action="store_true", help="Download existing files again")

    search = commands.add_parser("search", help="Find the occupations that match a query")
    search.add_argument("query", help="A job title or a question, in quotes")
    search.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder with the CSVs")
    search.add_argument("-k", type=_positive_int, default=5, help="Occupations to show")
    search.add_argument("--json", action="store_true", help="Print JSON instead of text")
    return parser


def load_index(data: Path) -> tuple[dict[str, noc.Occupation], BM25Index]:
    structure, elements = data / noc.STRUCTURE_FILE, data / noc.ELEMENTS_FILE
    if not structure.exists() or not elements.exists():
        raise FileNotFoundError(f"NOC files not found in {data}; run `nocrag download` first")
    occupations = noc.load_noc(structure, elements)
    return occupations, BM25Index(build_chunks(occupations.values()))


def _snippet(text: str, width: int = 160) -> str:
    return text if len(text) <= width else text[: width - 3].rsplit(" ", 1)[0] + "..."


def _run_download(args: argparse.Namespace) -> int:
    for path in noc.download(args.data, overwrite=args.overwrite):
        print(path)
    return EXIT_OK


def _run_search(args: argparse.Namespace) -> int:
    occupations, index = load_index(args.data)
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
                "passage": hit.best.text,
            }
            for hit in ranked
        ]
        print(json.dumps(results, indent=2))
        return EXIT_OK
    if not ranked:
        print("No occupation shares a term with the query.")
    for position, hit in enumerate(ranked, start=1):
        teer = occupations[hit.code].teer
        print(f"{position}. {hit.code} {hit.title} (TEER {teer}, score {hit.score:.2f})")
        print(f"   [{hit.best.section}] {_snippet(hit.best.text)}")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"download": _run_download, "search": _run_search}
    try:
        return handlers[args.command](args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
