"""W&B config helpers."""

from evopinn.train.logging_utils import (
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
    cfg = {"wandb": {"project": "EvoPINNacle"}}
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
            "project": "EvoPINNacle",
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
