"""W&B config helpers."""

from src.train.logging_utils import (
    filter_wandb_tags,
    resolve_wandb_group,
    sanitize_wandb_config,
    wandb_config_from_dict,
)


def test_resolve_wandb_group_prefers_wandb_block():
    cfg = {"group": "top", "wandb": {"group": "wandb_block"}}
    assert resolve_wandb_group(cfg) == "wandb_block"


def test_resolve_wandb_group_falls_back_to_top_level():
    cfg = {"group": "burgers1d_adam", "wandb": {}}
    assert resolve_wandb_group(cfg) == "burgers1d_adam"


def test_resolve_wandb_group_falls_back_to_problem_optimizer():
    cfg = {"wandb": {}}
    assert resolve_wandb_group(cfg, problem_name="burgers1d", optimizer_name="nsga2") == "burgers1d_nsga2"


def test_resolve_wandb_group_never_empty():
    cfg = {"wandb": {"group": ""}}
    assert resolve_wandb_group(cfg, run_name="my_run") == "my_run"


def test_wandb_config_from_dict_always_sets_group():
    cfg = {"wandb": {"project": "MyProject"}}
    wcfg = wandb_config_from_dict(
        cfg,
        defaults={},
        problem_name="burgers1d",
        optimizer_name="adam",
        run_name="burgers1d_adam_seed0",
    )
    assert wcfg.group == "burgers1d_adam"


def test_filter_wandb_tags_strips_seed_tags():
    assert filter_wandb_tags(["burgers1d", "adam", "seed0", "seed2"]) == ["burgers1d", "adam"]


def test_wandb_config_from_dict_strips_seed_tags():
    cfg = {
        "wandb": {
            "project": "MyProject",
            "tags": ["burgers1d", "nsga2", "moo", "seed1"],
        }
    }
    wcfg = wandb_config_from_dict(cfg, defaults={})
    assert wcfg.tags == ["burgers1d", "nsga2", "moo"]


def test_sanitize_wandb_config_removes_seed_fields():
    cfg = {
        "seed": 1,
        "optimizer": {"name": "adam", "kwargs": {"seed": 1, "learning_rate": 0.01}},
        "wandb": {"tags": ["adam", "seed1"]},
    }
    out = sanitize_wandb_config(cfg)
    assert "seed" not in out
    assert "seed" not in out["optimizer"]["kwargs"]
    assert out["wandb"]["tags"] == ["adam"]


def test_shell_overrides_wandb_project_entity_and_mode(tmp_path, monkeypatch):
    import yaml

    from src.train.runner import run_experiment

    cfg = yaml.safe_load(open("configs/smoke/burgers1d/soo/bp/adam/adam_seed2.yaml"))
    cfg["output_dir"] = str(tmp_path)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_PROJECT", "from-env")
    monkeypatch.setenv("WANDB_ENTITY", "env-entity")

    run_experiment(cfg, wandb_entity="from-arg")  # an argument beats the environment
    used = yaml.safe_load(next(tmp_path.rglob("config.yaml")).read_text())["wandb"]
    assert (used["project"], used["entity"], used["mode"]) == ("from-env", "from-arg", "disabled")
    assert used["enabled"] is False


def test_run_without_wandb_project_stops_unless_wandb_is_off(tmp_path, monkeypatch):
    import pytest
    import yaml

    from src.train.runner import run_experiment

    cfg = yaml.safe_load(open("configs/smoke/burgers1d/soo/bp/adam/adam_seed2.yaml"))
    cfg["output_dir"] = str(tmp_path)
    for var in ("WANDB_PROJECT", "WANDB_ENTITY", "WANDB_MODE"):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(ValueError, match="No W&B project"):
        run_experiment(cfg, wandb_mode="offline")
    run_experiment(cfg, wandb_mode="disabled")  # no project needed


def test_wall_clock_time_goes_to_wandb():
    from src.train.logging_utils import wandb_final_metrics, wandb_train_step_metrics

    step = wandb_train_step_metrics({"total_loss": 1.0, "elapsed_s": 12.5})
    assert step["time/elapsed_s"] == 12.5
    final = wandb_final_metrics({"wall_time_s": 30.0, "run_time_s": 41.0, "n_evals": 900})
    assert final == {"time/train_s": 30.0, "time/total_s": 41.0, "n_evals": 900.0}
