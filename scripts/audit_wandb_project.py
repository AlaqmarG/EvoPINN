#!/usr/bin/env python3
"""Verify every config YAML uses wandb.project=EvoPINNacle."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "EvoPINNacle"


def main() -> int:
    missing: list[str] = []
    wrong: list[tuple[str, str]] = []
    for path in sorted((ROOT / "configs").rglob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        project = (cfg.get("wandb") or {}).get("project")
        rel = path.relative_to(ROOT).as_posix()
        if project is None:
            missing.append(rel)
        elif project != EXPECTED:
            wrong.append((rel, str(project)))

    total = len(list((ROOT / "configs").rglob("*.yaml")))
    print(f"configs={total} ok={total - len(missing) - len(wrong)} missing={len(missing)} wrong={len(wrong)}")
    for rel in missing:
        print(f"MISSING  {rel}")
    for rel, proj in wrong:
        print(f"WRONG    {rel} -> {proj}")
    return 1 if missing or wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
