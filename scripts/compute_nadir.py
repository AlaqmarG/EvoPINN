"""Compute the fixed nadir for each problem and network found in the configs.

The result goes to configs/nadir.json, which every run reads, so all seeds and methods
of a problem and architecture share one NHV scale. Existing entries are kept unless
--force is given.

    python scripts/compute_nadir.py                 # all configs (smoke included)
    python scripts/compute_nadir.py configs/burgers1d --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    import yaml

    from src.metrics.nadir import (
        NADIR_FILE,
        NADIR_KEY_SEED,
        NADIR_SAMPLES,
        compute_nadir,
        nadir_entry_key,
        objective_labels,
        read_nadir_table,
        write_nadir_table,
    )
    from src.train.runner import problem_config_from_dict

    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("paths", nargs="*", default=[str(ROOT / "configs")])
    parser.add_argument("--samples", type=int, default=NADIR_SAMPLES)
    parser.add_argument("--force", action="store_true", help="Recompute existing entries")
    parser.add_argument("--output", type=str, default=str(NADIR_FILE))
    args = parser.parse_args(argv)

    configs: list[Path] = []
    for p in map(Path, args.paths):
        configs.extend(sorted(p.rglob("*.yaml")) if p.is_dir() else [p])

    # First config of each problem and network supplies the collocation settings.
    todo: dict[str, tuple[str, dict]] = {}
    for path in configs:
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        p = cfg.get("problem", {})
        pcfg = problem_config_from_dict(cfg)
        key = nadir_entry_key(
            p["name"], pcfg.width, pcfg.depth, pcfg.weight_init, pcfg.scale_inputs, pcfg.dtype
        )
        todo.setdefault(key, (p["name"], cfg))

    table = read_nadir_table(args.output)
    for key, (name, cfg) in sorted(todo.items()):
        if key in table and not args.force:
            print(f"{key}: kept {table[key]['nadir']}")
            continue
        pcfg = problem_config_from_dict(cfg)
        nadir = compute_nadir(name, pcfg, n_samples=args.samples, key_seed=NADIR_KEY_SEED)
        network = ("name", "width", "depth", "weight_init", "scale_inputs", "dtype")
        settings = {k: v for k, v in cfg["problem"].items() if k not in network}
        table[key] = {
            "nadir": [float(v) for v in nadir],
            "objectives": objective_labels(name),
            "n_samples": int(args.samples),
            "key_seed": NADIR_KEY_SEED,
            "problem_settings": settings,
        }
        print(f"{key}: {table[key]['nadir']}")
    out = write_nadir_table(table, args.output)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
