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


def add_airbrake_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--airbrake", help="name in config/airbrakes/ (default: the case's)")


def add_prediction_options(parser: argparse.ArgumentParser) -> None:
    """The air brake and the parts of the prediction plant (default: config/controllers/)."""
    add_airbrake_option(parser)
    parser.add_argument("--drag", choices=["split", "linearised"], help="D2 or D1")
    parser.add_argument("--atmosphere", choices=["isa", "flight"], help="E1 or E2 (known)")
    parser.add_argument("--wind", choices=["zero", "flight"], help="W1 or W2 (known)")
