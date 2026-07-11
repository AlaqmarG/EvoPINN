"""Move legacy reports into date/time folders."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

_STAMPED = re.compile(r"^evopinn_comparison_(\d{8})_(\d{6})\.tex$")
_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _time_label(hms: str) -> str:
    return f"{hms[:2]}-{hms[2:4]}-{hms[4:6]}"


def migrate_reports(reports_dir: Path, *, dry_run: bool = False) -> list[str]:
    """Organize reports as ``YYYY-MM-DD/HH-MM-SS/report.tex``."""
    moves: list[str] = []

    for path in sorted(reports_dir.glob("evopinn_comparison_*.tex")):
        match = _STAMPED.match(path.name)
        if not match:
            continue
        ymd, hms = match.groups()
        date_key = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
        time_key = _time_label(hms)
        target = reports_dir / date_key / time_key / "report.tex"
        moves.append(f"{path.name} -> {date_key}/{time_key}/report.tex")
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            path.unlink()

    for date_dir in sorted(reports_dir.iterdir()):
        if not date_dir.is_dir() or not _DATE_ONLY.match(date_dir.name):
            continue
        direct = date_dir / "report.tex"
        if not direct.exists():
            continue
        target = date_dir / "00-00-00" / "report.tex"
        moves.append(f"{date_dir.name}/report.tex -> {date_dir.name}/00-00-00/report.tex")
        if dry_run:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(direct), str(target))
        for extra in (
            "comparison_table.csv",
            "comparison_single_solution_means.csv",
            "comparison_multi_solution_means.csv",
        ):
            src = date_dir / extra
            if src.exists():
                shutil.move(str(src), str(target.parent / extra))
                moves.append(f"{date_dir.name}/{extra} -> {date_dir.name}/00-00-00/{extra}")

    if not dry_run:
        for path in reports_dir.glob("evopinn_comparison_*.tex"):
            if _STAMPED.match(path.name):
                path.unlink()

    return moves


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Migrate reports/ to date/time folders")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    reports_dir = root / args.reports_dir
    moves = migrate_reports(reports_dir, dry_run=args.dry_run)
    if not moves:
        print("No reports to migrate.")
        return 0
    label = "Would migrate" if args.dry_run else "Migrated"
    print(f"{label} {len(moves)} item(s):")
    for line in moves:
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
