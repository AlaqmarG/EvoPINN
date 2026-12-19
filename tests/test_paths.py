"""Path helpers for nested result folders."""

from src.utils.paths import resolve_result_subdir, resolve_run_dir


def test_result_dir_mirrors_config_path():
    cfg_path = "configs/burgers1d/moo/bp_free/nsga2/nsga2_seed0.yaml"
    cfg: dict = {}
    assert resolve_result_subdir(cfg, config_path=cfg_path) == "burgers1d/moo/bp_free/nsga2/nsga2_seed0"
    assert resolve_run_dir("results", cfg, config_path=cfg_path).as_posix() == (
        "results/burgers1d/moo/bp_free/nsga2/nsga2_seed0"
    )


def test_run_config_path_prefers_config_yaml(tmp_path):
    from src.utils.paths import run_config_path

    assert run_config_path(tmp_path) is None
    (tmp_path / "config_resolved.yaml").write_text("seed: 0\n")
    assert run_config_path(tmp_path) == tmp_path / "config_resolved.yaml"  # older runs
    (tmp_path / "config.yaml").write_text("seed: 0\n")
    assert run_config_path(tmp_path) == tmp_path / "config.yaml"
