"""Compatibility entry point for the unified BioVertebra CLI."""

from biovertebra.cli import main as biovertebra_main


def main() -> int:
    return biovertebra_main([])

if __name__ == "__main__":
    raise SystemExit(main())
