"""Fit a nightly rental price pipeline and retain the validation predictions."""
import argparse
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib.pyplot as plt
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder
import wandb
from wandb_utils.log_artifact import fetch, folder, publish, trace

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def review_days(dates, anchor):
    """Anchor to the training fold so a prediction cannot depend on its neighbors."""
    return (anchor - pd.to_datetime(dates[:, 0])).days.to_numpy().reshape(-1, 1)


def get_inference_pipeline(rf_config, max_tfidf_features, anchor):
    non_ordinal_categorical_preproc = make_pipeline(
        SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
    )
    numeric = ["minimum_nights", "number_of_reviews", "reviews_per_month",
               "calculated_host_listings_count", "availability_365", "longitude", "latitude"]
    date = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="2010-01-01"),
        FunctionTransformer(review_days, kw_args={"anchor": anchor})
    )
    title = make_pipeline(
        SimpleImputer(strategy="constant", fill_value=""),
        FunctionTransformer(np.ravel),
        TfidfVectorizer(max_features=max_tfidf_features, stop_words="english")
    )
    preprocessor = ColumnTransformer([
        ("room", OrdinalEncoder(categories=[["Shared room", "Private room", "Entire home/apt"]]),
         ["room_type"]),
        ("borough", non_ordinal_categorical_preproc, ["neighbourhood_group"]),
        ("numeric", SimpleImputer(strategy="constant", fill_value=0), numeric),
        ("date", date, ["last_review"]),
        ("title", title, ["name"])
    ])
    # Export all fitted transformations together with the estimator.
    sk_pipe = Pipeline([("preprocessor", preprocessor),
                        ("random_forest", RandomForestRegressor(**rf_config))])
    return sk_pipe


def go(args):
    with wandb.init(job_type="train_random_forest") as run:
        rf = json.loads(Path(args.rf_config).read_text())
        rf["random_state"] = args.random_seed
        run.config.update({**rf, "max_tfidf_features": args.max_tfidf_features})
        # Download the trainval W&B artifact, or read its local mirror in offline mode.
        frame = pd.read_csv(fetch(run, args.trainval_artifact))
        target = frame.pop("price")
        strata = frame[args.stratify_by] if args.stratify_by != "none" else None
        train, val, y_train, y_val = train_test_split(
            frame, target, test_size=args.val_size, stratify=strata, random_state=args.random_seed)
        anchor = pd.to_datetime(train.last_review).max()
        sk_pipe = get_inference_pipeline(rf, args.max_tfidf_features, anchor)

        # Fit only on the training fold. Preserve validation order for paired comparisons.
        start = perf_counter()
        sk_pipe.fit(train, y_train)
        seconds = perf_counter() - start
        pred = sk_pipe.predict(val)
        mae = mean_absolute_error(y_val, pred)
        r2 = r2_score(y_val, pred)
        logger.info("MAE: %.8f", mae)
        run.summary.update({"mae": mae, "r2": r2})

        # Export a complete MLflow package and verify singleton inference before logging it.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "random_forest_dir"
            mlflow.sklearn.save_model(sk_pipe, str(path), serialization_format="cloudpickle",
                                      pip_requirements=["scikit-learn==1.7.2", "scipy==1.16.1",
                                                        "pandas==2.3.2", "numpy==2.2.6"])
            loaded = mlflow.sklearn.load_model(str(path))
            np.testing.assert_allclose(loaded.predict(val.iloc[:1]), pred[:1], atol=1e-10, rtol=0)
            # W&B model artifact includes the forest settings and text budget.
            artifact = wandb.Artifact(args.output_artifact, type="model_export",
                                      description="NYC nightly asking price in USD",
                                      metadata={**rf, "words": args.max_tfidf_features})
            artifact.add_dir(str(path))
            publish(run, artifact, path)

        # Sum the actual output slices, including every one-hot borough column.
        importance = sk_pipe["random_forest"].feature_importances_
        weights = {key: float(importance[span].sum())
                   for key, span in sk_pipe["preprocessor"].output_indices_.items()
                   if key != "remainder"}
        fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
        ax.barh(list(weights), list(weights.values()))
        ax.set_xlabel("Share of impurity reduction")
        run.log({"feature_importance": wandb.Image(fig)})
        plt.close(fig)
        if run.offline:
            np.savez_compressed(folder(run.id + ".npz"), fit=train.id, ids=val.id,
                                truth=y_val, pred=pred)
            trace(run, mae=mae, r2=r2, seconds=seconds, weights=weights, anchor=str(anchor.date()),
                  words=args.max_tfidf_features, forest=rf)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train a rental price model")

    parser.add_argument(
        "--trainval_artifact",
        type=str,
        help="Artifact containing the training dataset. It will be split into train and validation"
    )

    parser.add_argument(
        "--val_size",
        type=float,
        help="Size of the validation split. Fraction of the dataset, or number of items",
    )

    parser.add_argument(
        "--random_seed",
        type=int,
        help="Seed for random number generator",
        default=42,
        required=False,
    )

    parser.add_argument(
        "--stratify_by",
        type=str,
        help="Column to use for stratification",
        default="none",
        required=False,
    )

    parser.add_argument(
        "--rf_config",
        help="Random forest configuration. A JSON dict that will be passed to the "
        "scikit-learn constructor for RandomForestRegressor.",
        default="{}",
    )

    parser.add_argument(
        "--max_tfidf_features",
        help="Maximum number of words to consider for the TFIDF",
        default=10,
        type=int
    )

    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name for the output serialized model",
        required=True,
    )

    args = parser.parse_args()

    go(args)
