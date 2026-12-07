"""Optuna hyperparameter search tracked as nested MLflow runs."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from train.data import get_datasets, make_loader
from train.train import train_model


def objective(trial: optuna.Trial) -> float:
    """Optuna objective: one trial = one child MLflow run."""
    config = {
        "architecture": trial.suggest_categorical(
            "architecture",
            ["mobilenet_v2", "mobilenet_v3_small", "resnet18"],
        ),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "learning_rate": trial.suggest_float(
            "learning_rate", 1e-5, 1e-2, log=True
        ),
        "epochs": trial.suggest_int("epochs", 2, 5),
        "seed": 42,
        "freeze_backbone": True,
    }

    train_ds, val_ds, _, class_names = get_datasets(
        val_fraction=0.2, seed=config["seed"]
    )
    train_loader = make_loader(
        train_ds, config["batch_size"], shuffle=True
    )
    val_loader = make_loader(
        val_ds, config["batch_size"], shuffle=False
    )

    with mlflow.start_run(nested=True, run_name=f"trial-{trial.number}"):
        mlflow.log_params(config)
        _model, best_val_acc = train_model(
            train_loader,
            val_loader,
            class_names,
            config,
            register_model=False,
        )

        trial.report(best_val_acc, step=config["epochs"] - 1)
        if trial.should_prune():
            raise optuna.TrialPruned()

        mlflow.log_metric("best_val_accuracy", best_val_acc)

    return best_val_acc


def run_search(n_trials: int = 10) -> None:
    """Run the Optuna study and log a parent run."""
    mlflow.set_experiment("/Shared/lab3-hpo")

    sampler = TPESampler(seed=42)
    pruner = MedianPruner(n_startup_trials=3, n_warmup_steps=1)
    study = optuna.create_study(
        direction="maximize", sampler=sampler, pruner=pruner
    )

    with mlflow.start_run(run_name="optuna-study"):
        study.optimize(objective, n_trials=n_trials)

        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("best_params", json.dumps(study.best_params))
        mlflow.log_metric("best_value", study.best_value)

        trials_df = study.trials_dataframe()
        trials_path = Path("optuna_trials.csv")
        trials_df.to_csv(trials_path, index=False)
        mlflow.log_artifact(str(trials_path), artifact_path="optuna")
        trials_path.unlink()

        best_config = dict(study.best_params)
        best_config["seed"] = 42
        best_config["epochs"] = max(best_config["epochs"], 5)
        best_config["freeze_backbone"] = True

        train_ds, val_ds, _, class_names = get_datasets(
            val_fraction=0.2, seed=best_config["seed"]
        )
        train_loader = make_loader(
            train_ds, best_config["batch_size"], shuffle=True
        )
        val_loader = make_loader(
            val_ds, best_config["batch_size"], shuffle=False
        )

        with mlflow.start_run(
            nested=True, run_name="best-model"
        ):
            mlflow.log_params(best_config)
            _model, best_val_acc = train_model(
                train_loader,
                val_loader,
                class_names,
                best_config,
                register_model=True,
                registered_model_name="workspace.default.lab3_pet_classifier",
            )
            mlflow.log_metric("best_val_accuracy", best_val_acc)
            print(
                f"Best model registered. Val accuracy: {best_val_acc:.4f}"
            )


if __name__ == "__main__":
    run_search(n_trials=10)