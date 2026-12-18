# NYC rental pricing pipeline

Estimate USD per night on listings priced from 10 through 350. This local study derives from Udacity's rental pipeline. See LICENSE.txt. [W&B project](https://wandb.ai/minghui97-personal/nyc_airbnb) · [GitHub repository](https://github.com/minghui97/nyc-airbnb) · [Releases](https://github.com/minghui97/nyc-airbnb/releases)

## Run locally

Use Linux and Python 3.13. Install requirements.txt into an isolated environment. Use a second Python 3.12 kernel with eda-requirements.txt for EDA.ipynb. The local entry point runs each MLflow project in the active environment. Keep the component Conda specifications for reference. The two older requests pins conflicted with the W&B dependency on sentry-sdk. The lock uses 2.31.0.

Run at repository root. Use an empty STORE per experiment and only one writer. Local W&B records are accompanied by a private artifact mirror with run IDs, digests, latest pointers and explicit reference and prod files. Keep these outside version control.

```bash
export STORE=$(mktemp -d)
export WANDB_MODE=offline WANDB_DIR="$STORE" MLFLOW_TRACKING_URI="file:$STORE/mlruns"
mlflow run . --env-manager local -P steps=download
# Execute EDA.ipynb with the same environment variables.
mlflow run . --env-manager local -P steps=basic_cleaning
cp "$STORE/clean_sample.csv/latest" "$STORE/clean_sample.csv/reference"
mlflow run . --env-manager local -P steps=data_check,data_split,train_random_forest
```

The released configuration uses the selected validation settings. To reproduce the original initial run and search, use these two commands after splitting in place of the released training step.

```bash
mlflow run . --env-manager local -P steps=train_random_forest \
  -P hydra_options="modeling.max_tfidf_features=5 modeling.random_forest.max_features=0.5"
mlflow run . --env-manager local -P steps=train_random_forest \
  -P hydra_options="modeling.max_tfidf_features=10,15,30 modeling.random_forest.max_features=0.1,0.33,0.5,0.75,1 -m"
```

Inspect events.jsonl for the minimum validation MAE among runs with the same trainval input. Use its run ID below. The test step stays out of the default training flow. Only load trusted model files.

```bash
printf '%s' "$WINNING_RUN" > "$STORE/random_forest_export/prod"
mlflow run . --env-manager local -P steps=test_regression_model
mlflow run . --env-manager local -P hydra_options="etl.sample=sample2.csv"
```

Keep reference fixed when moving to sample2. The first release should fail the boundary test. The patch should filter invalid coordinates before validation and export a new candidate. Never assume prod has changed after retraining.

## Interpretation

The input CSV has asking prices rather than realized bookings. The estimator uses ordered room type, one-hot borough, zero-imputed counts and coordinates, days since review relative to the training fold, and a title vocabulary learned during fitting. The date anchor remains fixed for single-record scoring. The next evaluation should reserve a later week and separate hosts across folds. Missing borough values may be imputed at prediction time but training data must pass the borough contract.

In online mode the artifact helper uses W&B reads, writes and aliases. That mode requires separately configured access and manually assigned reference and prod aliases. Use the two release tags to reproduce the boundary regression and correction.

