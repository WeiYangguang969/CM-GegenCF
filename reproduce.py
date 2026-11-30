"""Portable entry point for a synthetic smoke check and complete-model evaluation."""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "model", "help"), nargs="?", default="help")
    parser.epilog = ("smoke needs no dataset; model evaluates every supplied evaluation user. "
                     "See docs/REPRODUCE.md for historical study dependencies.")
    if not argv or argv == ["help"]:
        parser.print_help()
        return 0
    if argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    command = parser.parse_args(argv[:1]).command
    if command == "help":
        parser.print_help()
        return 0
    from scripts.run_model import main as run_model
    return run_model((["--smoke"] if command == "smoke" else []) + argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
