"""CLI: run a single EvoPINN experiment from YAML."""

from __future__ import annotations

import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    from evopinn.train.runner import cli_run

    return cli_run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
