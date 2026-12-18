"""`tritkit` command line entry point.

The commands are thin adapters over the public Python API; see `commands.py`
for the handlers and `parser.py` for the argument definitions.
"""

from __future__ import annotations

import sys

from ..errors import TritkitError
from .parser import build_parser

__all__ = ["build_parser", "main"]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130
    except TritkitError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
