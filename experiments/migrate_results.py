"""Move legacy flat result dirs into nested layout matching configs/."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.config_paths import migrate_all_results


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Migrate results/ to nested layout")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--configs-dir", type=str, default="configs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    results_root = root / args.results_dir
    configs_dir = root / args.configs_dir
    moves = migrate_all_results(results_root, configs_dir, dry_run=args.dry_run)
    if not moves:
        print("No result directories to migrate.")
        return 0
    label = "Would move" if args.dry_run else "Moved"
    print(f"{label} {len(moves)} result directories:")
    for line in moves:
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
