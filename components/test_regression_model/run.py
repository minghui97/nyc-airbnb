#!/usr/bin/env python
"""
This step takes the best model, selected by the "prod" alias, and tests it against the test dataset
"""
import argparse
import numpy as np
from wandb_utils.log_artifact import folder, trace
import logging
import wandb
from wandb_utils.log_artifact import fetch
import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error



logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):

    run = wandb.init(job_type="test_model")
    run.config.update(args)

    logger.info("Downloading artifacts")
    # Download input artifact. This will also log that this script is using this
    # particular version of the artifact
    model_local_path = fetch(run, args.mlflow_model, model=True)

    # Download test dataset
    test_dataset_path = fetch(run, args.test_dataset)

    # Read test dataset
    X_test = pd.read_csv(test_dataset_path)
    y_test = X_test.pop("price")

    logger.info("Loading model and performing inference on test set")
    sk_pipe = mlflow.sklearn.load_model(model_local_path)
    y_pred = sk_pipe.predict(X_test)

    logger.info("Scoring")
    r_squared = sk_pipe.score(X_test, y_test)

    mae = mean_absolute_error(y_test, y_pred)

    logger.info(f"Score: {r_squared}")
    logger.info(f"MAE: {mae}")

    # Log MAE and r2
    run.summary['r2'] = r_squared
    run.summary['mae'] = mae
    if run.offline:
        np.savez_compressed(folder(run.id + ".npz"), ids=X_test.id, truth=y_test, pred=y_pred)
        trace(run, mae=mae, r2=r_squared)
    run.finish()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Test the provided model against the test dataset")

    parser.add_argument(
        "--mlflow_model",
        type=str, 
        help="Input MLFlow model",
        required=True
    )

    parser.add_argument(
        "--test_dataset",
        type=str, 
        help="Test dataset",
        required=True
    )

    args = parser.parse_args()

    go(args)
