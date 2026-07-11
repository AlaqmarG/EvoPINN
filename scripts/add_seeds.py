#!/usr/bin/env python3
"""Add experiment YAMLs for extra seeds by cloning seed-0 templates."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
SKIP_PARTS = frozenset({"smoke", "mopso"})


def clone_seed(template: Path, new_seed: int, *, overwrite: bool) -> Path | None:
    cfg = yaml.safe_load(template.read_text(encoding="utf-8"))
    base = template.stem.rsplit("_seed", 1)[0]
    new_path = template.parent / f"{base}_seed{new_seed}.yaml"
    if new_path.exists() and not overwrite:
        return None

    run_name = str(cfg["run_name"])
    new_run_name = re.sub(r"_seed\d+$", f"_seed{new_seed}", run_name)
    subdir = str(cfg["result_subdir"])
    new_subdir = re.sub(r"_seed\d+$", f"_seed{new_seed}", subdir)

    cfg["seed"] = new_seed
    cfg["run_name"] = new_run_name
    cfg["wandb"]["name"] = new_run_name
    cfg["result_subdir"] = new_subdir

    new_path.parent.mkdir(parents=True, exist_ok=True)
    new_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return new_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    created: list[str] = []
    skipped = 0
    for template in sorted(CONFIGS.rglob("*_seed0.yaml")):
        if SKIP_PARTS.intersection(template.parts):
            continue
        for seed in args.seeds:
            out = clone_seed(template, seed, overwrite=args.overwrite)
            if out is None:
                skipped += 1
                continue
            created.append(out.relative_to(ROOT).as_posix())

    print(f"created={len(created)} skipped_existing={skipped}")
    for rel in created:
        print(rel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
