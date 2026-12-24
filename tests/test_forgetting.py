"""The forgetting probe (``src.metrics.forgetting``, ``probe:`` in a config)."""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from src.metrics.forgetting import ForgettingProbe
from src.optimizers.base import Budget
from src.optimizers.bp.optimizers import AdamOptimizer
from src.optimizers.bp_free.soo.openes import OpenESOptimizer
from src.sampling import Fixed, Resample
from tests.test_sampling import _config, _fitness


@pytest.mark.parametrize("method", [AdamOptimizer, OpenESOptimizer])
@pytest.mark.parametrize("sampling", [Fixed(), Resample()])
def test_probe_keeps_a_set_every_few_steps(tmp_path, method, sampling):
    fit = _fitness(sampling=sampling)
    probe = ForgettingProbe(fit, every=2, seed=0)
    budget = Budget(max_steps=6, population_size=8, probe=probe)
    method(seed=0).minimize(fit, np.asarray(fit.initial_vector()), budget)
    probe.save(tmp_path / "probe.npz")
    saved = np.load(tmp_path / "probe.npz")
    np.testing.assert_array_equal(saved["steps"], [0, 2, 4, 6])
    seen, k = saved["seen"], fit.n_objectives()
    assert seen.shape == (4, 4, k) and saved["unseen"].shape == (4, k)
    assert np.isnan(seen[np.triu_indices(4, 1)]).all()
    assert np.isfinite(seen[np.tril_indices(4)]).all()
    row = seen[-1, :, 0]
    if sampling.changes:
        assert len(np.unique(row)) == 4  # a new set at each probe
    else:
        np.testing.assert_allclose(row, row[0])  # the same points throughout


def test_runner_saves_the_probe(tmp_path):
    from src.train.runner import run_experiment

    cfg = _config("adam", {"name": "resample"})
    cfg.update(paradigm="bp", probe={"every": 1})
    run_experiment(cfg, output_dir=tmp_path, wandb_mode="disabled")
    saved = np.load(tmp_path / "run" / "probe.npz")
    np.testing.assert_array_equal(saved["steps"], [0, 1, 2])
