"""Path helpers for nested results and logs."""

from evopinn.paths import resolve_log_dir, resolve_log_path, resolve_result_subdir


def test_log_dir_mirrors_config_path():
    cfg = {"result_subdir": "burgers1d/soo/gd/adam/adam_seed0"}
    assert resolve_log_dir("logs", cfg).as_posix() == "logs/burgers1d/soo/gd/adam/adam_seed0"


def test_log_path_from_config_file():
    cfg_path = "configs/burgers1d/moo/ea/nsga2/nsga2_seed0.yaml"
    cfg: dict = {}
    subdir = resolve_result_subdir(cfg, config_path=cfg_path)
    assert subdir == "burgers1d/moo/ea/nsga2/nsga2_seed0"
    assert resolve_log_path("logs", cfg, config_path=cfg_path).as_posix() == (
        "logs/burgers1d/moo/ea/nsga2/nsga2_seed0/run.log"
    )
