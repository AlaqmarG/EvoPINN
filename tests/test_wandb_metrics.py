"""W&B metric mapping."""

from src.train.logging_utils import (
    wandb_eval_metrics,
    wandb_final_metrics,
    wandb_mo_eval_metrics,
    wandb_mo_metrics,
    wandb_mo_train_metrics,
    wandb_train_step_metrics,
)


def test_wandb_train_step_metrics_maps_losses():
    out = wandb_train_step_metrics(
        {
            "total_loss": 1.2,
            "dyn_loss": 1.0,
            "initial_condition": 0.1,
            "boundary_loss": 0.1,
        }
    )
    assert out == {
        "total_loss/train": 1.2,
        "dyn_loss/train": 1.0,
        "initial_condition_loss/train": 0.1,
        "boundary_loss/train": 0.1,
    }


def test_wandb_train_step_payload_includes_mo_metrics():
    metrics = {
        "total_loss": 1.0,
        "dyn_loss": 0.5,
        "initial_condition": 0.25,
        "boundary_loss": 0.25,
        "hypervolume": 0.3,
        "normalized_hypervolume": 1.2,
        "pareto_size": 64,
        "spacing": 0.01,
    }
    out = {**wandb_train_step_metrics(metrics), **wandb_mo_train_metrics(metrics)}
    assert out["total_loss/train"] == 1.0
    assert out["hypervolume/train"] == 0.3
    assert out["norm_hypervolume/train"] == 1.2
    assert out["mo_metrics/pareto_size"] == 64.0


def test_wandb_eval_metrics_maps_residuals():
    metrics = {
        "residuals": {
            "total": 1.2,
            "dyn_loss": 1.0,
            "initial_condition": 0.1,
            "boundary_loss": 0.1,
        },
    }
    out = wandb_eval_metrics(metrics)
    assert out == {
        "total_loss/eval": 1.2,
        "dyn_loss/eval": 1.0,
        "initial_condition_loss/eval": 0.1,
        "boundary_loss/eval": 0.1,
    }


def test_wandb_mo_eval_metrics_maps_hypervolume():
    metrics = {
        "hypervolume": 0.3,
        "normalized_hypervolume": 1.5,
        "spacing": 0.01,
        "pareto_size": 64,
    }
    out = wandb_mo_eval_metrics(metrics)
    assert out == {
        "hypervolume/eval": 0.3,
        "norm_hypervolume/eval": 1.5,
    }


def test_wandb_mo_metrics_falls_back_to_legacy_hypervolume_3d():
    out = wandb_mo_metrics({"hypervolume_3d": 0.42})
    assert out == {"hypervolume/eval": 0.42}


def test_wandb_final_metrics_combines_eval_and_mo():
    metrics = {
        "residuals": {
            "total": 1.0,
            "dyn_loss": 0.8,
            "initial_condition": 0.1,
            "boundary_loss": 0.1,
        },
        "hypervolume": 0.42,
        "normalized_hypervolume": 1.1,
        "test": {"pde": 0.5, "ic": 0.0, "bc": 0.2, "total": 0.7, "n_domain": 4096},
    }
    out = wandb_final_metrics(metrics)
    assert {k: v for k, v in out.items() if k.startswith("test/")} == {
        "test/pde": 0.5,
        "test/ic": 0.0,
        "test/bc": 0.2,
        "test/total": 0.7,
    }
    assert out["total_loss/eval"] == 1.0
    assert out["hypervolume/eval"] == 0.42
    assert out["norm_hypervolume/eval"] == 1.1
    assert not any(k.startswith("solution/") for k in out)


def test_wandb_final_metrics_adds_the_solution_measures():
    solution = {"relative_l2": 0.43, "relative_l1": 0.2, "max_abs_error": 1.8}
    out = wandb_final_metrics({"relative_l2": 0.43}, solution)
    assert {k: v for k, v in out.items() if k.startswith("solution/")} == {
        "solution/relative_l2": 0.43,
        "solution/relative_l1": 0.2,
        "solution/max_abs_error": 1.8,
    }
