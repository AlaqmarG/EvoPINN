"""Path helpers for nested results and logs."""

from src.utils.paths import resolve_log_dir, resolve_log_path, resolve_result_subdir


def test_log_dir_mirrors_config_path():
    cfg = {"result_subdir": "burgers1d/soo/bp/adam/adam_seed0"}
    assert resolve_log_dir("logs", cfg).as_posix() == "logs/burgers1d/soo/bp/adam/adam_seed0"


def test_log_path_from_config_file():
    cfg_path = "configs/burgers1d/moo/bp_free/nsga2/nsga2_seed0.yaml"
    cfg: dict = {}
    subdir = resolve_result_subdir(cfg, config_path=cfg_path)
    assert subdir == "burgers1d/moo/bp_free/nsga2/nsga2_seed0"
    assert resolve_log_path("logs", cfg, config_path=cfg_path).as_posix() == (
        "logs/burgers1d/moo/bp_free/nsga2/nsga2_seed0/run.log"
    )


def test_run_config_path_prefers_config_yaml(tmp_path):
    from src.utils.paths import run_config_path

    assert run_config_path(tmp_path) is None
    (tmp_path / "config_resolved.yaml").write_text("seed: 0\n")
    assert run_config_path(tmp_path).name == "config_resolved.yaml"  # older runs
    (tmp_path / "config.yaml").write_text("seed: 0\n")
    assert run_config_path(tmp_path).name == "config.yaml"
