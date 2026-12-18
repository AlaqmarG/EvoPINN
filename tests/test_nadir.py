"""Fixed nadir per problem and architecture (configs/nadir.json)."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from src.metrics.nadir import (
    NADIR_FILE,
    load_nadir,
    nadir_entry_key,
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
        key = nadir_entry_key(p["name"], p.get("width", 32), p.get("depth", 3))
        assert key in table, f"{path} has no nadir entry {key}"
        nadir = np.asarray(table[key]["nadir"])
        assert nadir.shape == (3,) and np.all(nadir > 0)


def test_load_nadir_roundtrip_and_missing(tmp_path):
    path = tmp_path / "nadir.json"
    write_nadir_table({nadir_entry_key("p", 4, 2): {"nadir": [1.0, 2.0, 3.0]}}, path)
    np.testing.assert_allclose(load_nadir("p", 4, 2, path), [1.0, 2.0, 3.0])
    with pytest.raises(KeyError, match="compute_nadir"):
        load_nadir("p", 8, 2, path)


@pytest.mark.parametrize("name", sorted(PROBLEM_REGISTRY))
def test_every_problem_has_a_nadir_for_the_default_network(name):
    """Without an entry the runner stops before training (load_nadir raises KeyError)."""
    nadir = load_nadir(name, 20, 3)
    assert nadir.shape == (3,) and np.all(np.isfinite(nadir)) and np.all(nadir >= 0)
