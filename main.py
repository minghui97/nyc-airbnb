"""Run the selected NYC rental steps with one pinned environment per workflow."""
import json
import os
from pathlib import Path

import hydra
import mlflow


@hydra.main(version_base="1.3", config_path=".", config_name="config")
def go(config):
    base = Path(hydra.utils.get_original_cwd())
    components = base / config.main.components_repository
    os.environ.update(WANDB_PROJECT=config.main.project_name,
                      WANDB_RUN_GROUP=config.main.experiment_name,
                      PYTHONPATH=str(components))
    default = ["download", "basic_cleaning", "data_check", "data_split", "train_random_forest"]
    steps = default if config.main.steps == "all" else config.main.steps.split(",")
    if set(steps) - set(default + ["test_regression_model"]):
        raise ValueError(f"Unknown pipeline step in {steps}")

    def launch(path, **parameters):
        run = mlflow.run(str(path), "main", env_manager="local", parameters=parameters)
        print("STEP", path.name, run.run_id, flush=True)

    a, etl, m = config.artifacts, config.etl, config.modeling
    bounds = dict(min_price=etl.min_price, max_price=etl.max_price)
    split = dict(random_seed=m.random_seed, stratify_by=m.stratify_by)
    if "download" in steps:
        launch(components / "get_data", sample=etl.sample, artifact_name=a.raw,
               artifact_type="raw_data", artifact_description="Raw file as downloaded")
    if "basic_cleaning" in steps:
        launch(base / "src/basic_cleaning", input_artifact=a.raw + ":latest",
               output_artifact=a.clean, output_type=a.clean_type,
               output_description=a.description, **bounds)
    if "data_check" in steps:
        launch(base / "src/data_check", csv=a.clean + ":latest", ref=a.clean + ":reference",
               kl_threshold=config.data_check.kl_threshold, **bounds)
    if "data_split" in steps:
        launch(components / "train_val_test_split", input=a.clean + ":latest",
               test_size=m.test_size, **split)
    if "train_random_forest" in steps:
        rf_config = os.path.abspath("rf_config.json")
        with open(rf_config, "w+") as fp:
            json.dump(dict(config["modeling"]["random_forest"].items()), fp)
        launch(base / "src/train_random_forest", trainval_artifact=a.trainval + ":latest",
               val_size=m.val_size, rf_config=rf_config, max_tfidf_features=m.max_tfidf_features,
               output_artifact=a.model, **split)
    if "test_regression_model" in steps:
        launch(components / "test_regression_model", mlflow_model=a.model + ":prod",
               test_dataset=a.test + ":latest")


if __name__ == "__main__":
    go()
