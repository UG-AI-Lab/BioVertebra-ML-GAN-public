from __future__ import annotations

import argparse
import importlib
import sys
from dataclasses import dataclass
from typing import Callable

from biovertebra import __version__

@dataclass(frozen=True)
class Command:
    module: str
    function: str
    description: str


COMMANDS = {
    "build-cohort": Command(
        "biovertebra.preprocessing.verse.research_builder",
        "main",
        "Build the labeled VerSe cohort from downloaded data.",
    ),
    "extract-body": Command(
        "biovertebra.preprocessing.extract_body.cli",
        "main",
        "Isolate vertebral bodies from multi-label segmentations.",
    ),
    "straighten": Command(
        "biovertebra.preprocessing.straighten.cli",
        "main",
        "Straighten the spine and create per-vertebra crops.",
    ),
    "prepare-folds": Command(
        "biovertebra.paper1.prepare_folds",
        "main",
        "Create the recorded patient-level cross-validation splits.",
    ),
    "make-training-sample": Command(
        "biovertebra.sample_five_fold",
        "main",
        "Create a synthetic paper-structured five-fold GAN training sample.",
    ),
    "train-gan": Command(
        "biovertebra.gan.cli",
        "main",
        "Train or evaluate one GAN, selected folds, or all five folds.",
    ),
    "generate-folds": Command(
        "biovertebra.paper1.fold_generation",
        "main",
        "Generate fold-specific pseudo-healthy reconstructions.",
    ),
    "evaluate-generated": Command(
        "biovertebra.paper1.run_generated_eval",
        "main",
        "Run and pool fold-local and OOF downstream evaluations.",
    ),
    "reproduce-paper": Command(
        "biovertebra.reproduce",
        "main",
        "Run the historical five-generator workflow (not the JBHI study).",
    ),
    "jbhi": Command(
        "biovertebra.jbhi.__main__",
        "main",
        "Run the VerSe demo or reproduce the pair-excluded primary analysis.",
    ),
    "paper1": Command(
        "biovertebra.paper1.cli",
        "main",
        "Run an audit, feature, evaluation, or report stage for the historical five-generator workflow.",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biovertebra",
        description="BioVertebra preprocessing, GAN training, inference, and paper evaluation.",
        epilog="Run 'biovertebra <command> --help' for command-specific options.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("command", nargs="?", choices=tuple(COMMANDS), help="Workflow command to run.")
    parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    lines = ["commands:"]
    width = max(len(name) for name in COMMANDS)
    lines.extend(f"  {name:<{width}}  {command.description}" for name, command in COMMANDS.items())
    parser.epilog = "\n".join(lines) + "\n\nRun 'biovertebra <command> --help' for command-specific options."
    return parser


def _resolve(command: Command) -> Callable[[list[str] | None], int | None]:
    module = importlib.import_module(command.module)
    return getattr(module, command.function)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not argv:
        parser.print_help()
        return 0
    namespace = parser.parse_args(argv)
    if namespace.command is None:
        parser.print_help()
        return 0
    original_program = sys.argv[0]
    sys.argv[0] = f"biovertebra {namespace.command}"
    try:
        result = _resolve(COMMANDS[namespace.command])(namespace.args)
    finally:
        sys.argv[0] = original_program
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
