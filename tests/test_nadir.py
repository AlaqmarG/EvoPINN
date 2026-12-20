"""Fixed nadir per problem and architecture (configs/nadir.json)."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from src.metrics.nadir import (
    NADIR_FILE,
    load_nadir,
    nadir_entry_key,
    objective_labels,
    read_nadir_table,
    write_nadir_table,
)
from src.problems import PROBLEM_REGISTRY
from src.utils.configs import discover_configs


def test_every_config_has_a_stored_nadir():
    table = read_nadir_table()
    configs = discover_configs(NADIR_FILE.parent, include_smoke=True)
    assert configs
    for path in configs:
        p = yaml.safe_load(path.read_text())["problem"]
        key = nadir_entry_key(
            p["name"],
            p.get("width", 32),
            p.get("depth", 3),
            p.get("weight_init", "default"),
            p.get("scale_inputs", False),
            p.get("dtype", "float64"),
        )
        assert key in table, f"{path} has no nadir entry {key}"
        nadir = np.asarray(table[key]["nadir"])
        assert table[key]["objectives"] == objective_labels(p["name"])
        assert nadir.shape == (len(objective_labels(p["name"])),) and np.all(nadir > 0)


def test_load_nadir_roundtrip_and_missing(tmp_path):
    path = tmp_path / "nadir.json"
    entry = {"nadir": [1.0, 2.0, 3.0], "objectives": ["PDE", "IC", "BC"]}
    write_nadir_table({nadir_entry_key("p", 4, 2): entry}, path)
    np.testing.assert_allclose(load_nadir("p", 4, 2, path), [1.0, 2.0, 3.0])
    with pytest.raises(KeyError, match="compute_nadir"):
        load_nadir("p", 8, 2, path)


def test_load_nadir_refuses_an_entry_for_other_objectives(tmp_path):
    path = tmp_path / "nadir.json"
    entry = {"nadir": [1.0, 0.0, 3.0], "objectives": ["PDE", "IC", "BC"]}
    write_nadir_table({nadir_entry_key("p", 4, 2): entry}, path)
    np.testing.assert_allclose(load_nadir("p", 4, 2, path, labels=["PDE", "IC", "BC"]), [1, 0, 3])
    with pytest.raises(ValueError, match="--force"):
        load_nadir("p", 4, 2, path, labels=["PDE", "BC"])


@pytest.mark.parametrize("name", sorted(PROBLEM_REGISTRY))
def test_every_problem_has_a_nadir_for_the_default_network(name):
    """Without an entry the runner stops before training (load_nadir raises KeyError).

    One value per objective of the problem, none of them 0 (a 0 would mean an objective
    the problem does not have).
    """
    labels = objective_labels(name)
    nadir = load_nadir(name, 20, 3, labels=labels)
    assert nadir.shape == (len(labels),) and np.all(np.isfinite(nadir)) and np.all(nadir > 0)
