"""The command line options that several runs have."""

import argparse

from utils.case.load_case import MODELS


def case_parser(description: str, samples: int | None = None) -> argparse.ArgumentParser:
    """<case> [--model ...], and [--samples N] if a default number is given."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("case", help="name in config/cases/")
    parser.add_argument(
        "--model", choices=MODELS, help="point mass or 2D with rotation (default: the case's)"
    )
    if samples is not None:
        parser.add_argument("--samples", type=int, default=samples, help="Monte Carlo flights")
    return parser
