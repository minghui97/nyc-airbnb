# NYC rental pricing pipeline

Estimate USD per night on listings priced from 10 through 350. This local study derives from Udacity's rental pipeline. See LICENSE.txt. [W&B project](https://wandb.ai/minghui97-personal/nyc_airbnb) · [GitHub repository](https://github.com/minghui97/nyc-airbnb) · [Releases](https://github.com/minghui97/nyc-airbnb/releases)

## Hosted runs · 17 December 2026 (Denver)

[W&B run and artifact manifest](evidence/wandb.json) · [Production lineage](evidence/lineage.png) · [Interactive lineage](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/model_export/random_forest_export/v1/lineage)

The first [download](evidence/sample.txt) produced 20,000 rows. Inclusive price filtering retained 19,001. The cleaning run preserved 3,758 missing dates. The reference alias is pinned to clean_sample.csv:v0. [Six data checks passed](evidence/split.txt) before the split. All training runs below used trainval_data.csv:v0, seed 42, 100 trees, depth 15 and 10 title features.

| [Hydra sweep](evidence/sweep.txt) | max_features | Validation MAE (USD) | Validation R² | Export |
|---|---:|---:|---:|---|
| [6c4s2pzd](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/6c4s2pzd) | 0.1 | 36.29698 | 0.51892 | [random_forest_export:v0](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/model_export/random_forest_export/v0) |
| [9jcm5aub](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/9jcm5aub) | 0.33 | 33.78540 | 0.56510 | [random_forest_export:v1](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/model_export/random_forest_export/v1) |
| [u8mnyeqc](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/u8mnyeqc) | 0.5 | 33.87834 | 0.56081 | [random_forest_export:v2](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/model_export/random_forest_export/v2) |

**Production choice.** v1 had the lowest validation MAE on that split. The [held-out evaluation](evidence/test.txt) loaded random_forest_export:prod (v1) and test_data.csv:v0. On 3,801 rows MAE was $33.40755 and R² was 0.57860, compared with $33.78540 and 0.56510 on validation. The earlier test file remains pinned in the manifest even after the second batch changed latest.

### Release regression on sample2.csv

- [1.0.0](https://github.com/minghui97/nyc-airbnb/releases/tag/1.0.0) reconstructs the pre-filter implementation from the submitted solution. Running the checked-out tag on sample2 left 46,428 price-qualified rows. [test_proper_boundaries failed](evidence/baseline.txt) on one row and the pipeline stopped before splitting. W&B reports its tracking session as finished. The pytest exit and MLflow failure determine the test result.
- [1.0.1](https://github.com/minghui97/nyc-airbnb/releases/tag/1.0.1) adds the coordinate filter. The [same six tests passed](evidence/patch.txt) on 46,427 rows. Training on the new split produced v3 with validation MAE $31.88895 and R² 0.59530. Reloading v3 on test_data.csv:v1 gave $33.08463 and 0.58903. The sample changed, so comparing the two validation scores cannot establish an improvement. v3 stays latest and v1 retains prod.

Each release includes a ZIP of the corresponding downloaded MLflow model (v1 or v3). Extract to a directory and load with `mlflow.sklearn.load_model(directory)` in the pinned environment, only for trusted files.

### Hosted artifact index

| Stage | Run | Inputs | Outputs |
|---|---|---|---|
| download_file | [wdyual4m](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/wdyual4m) | source CSV | [sample.csv:v0](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/raw_data/sample.csv/v0) (20,000 rows) |
| basic_cleaning | [qpqmsq8s](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/qpqmsq8s) | sample.csv:v0 | [clean_sample.csv:v0](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/clean_sample/clean_sample.csv/v0) (19,001 rows) |
| data_tests | [j1bboznt](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/j1bboznt) | clean_sample.csv:v0 | metrics or checks |
| train_val_test_split | [9tkks77k](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/9tkks77k) | clean_sample.csv:v0 | [trainval_data.csv:v0](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/trainval_data/trainval_data.csv/v0) (15,200 rows), [test_data.csv:v0](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/test_data/test_data.csv/v0) (3,801 rows) |
| train_random_forest | [6c4s2pzd](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/6c4s2pzd) | trainval_data.csv:v0 | [random_forest_export:v0](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/model_export/random_forest_export/v0) |
| train_random_forest | [9jcm5aub](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/9jcm5aub) | trainval_data.csv:v0 | [random_forest_export:v1](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/model_export/random_forest_export/v1) |
| train_random_forest | [u8mnyeqc](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/u8mnyeqc) | trainval_data.csv:v0 | [random_forest_export:v2](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/model_export/random_forest_export/v2) |
| test_model | [dx3zixky](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/dx3zixky) | random_forest_export:v1, test_data.csv:v0 | metrics or checks |
| download_file | [buprparj](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/buprparj) | source CSV | [sample.csv:v1](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/raw_data/sample.csv/v1) (48,895 rows) |
| basic_cleaning | [axe6kvkn](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/axe6kvkn) | sample.csv:v1 | [clean_sample.csv:v1](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/clean_sample/clean_sample.csv/v1) (46,428 rows) |
| data_tests | [prq7pj9t](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/prq7pj9t) | clean_sample.csv:v1, clean_sample.csv:v0 | metrics or checks |
| download_file | [zrt325gz](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/zrt325gz) | source CSV | [sample.csv:v1](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/raw_data/sample.csv/v1) (48,895 rows) |
| basic_cleaning | [e5vp7uap](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/e5vp7uap) | sample.csv:v1 | [clean_sample.csv:v2](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/clean_sample/clean_sample.csv/v2) (46,427 rows) |
| data_tests | [21xgn35j](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/21xgn35j) | clean_sample.csv:v2, clean_sample.csv:v0 | metrics or checks |
| train_val_test_split | [rad2yamv](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/rad2yamv) | clean_sample.csv:v2 | [trainval_data.csv:v1](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/trainval_data/trainval_data.csv/v1) (37,141 rows), [test_data.csv:v1](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/test_data/test_data.csv/v1) (9,286 rows) |
| train_random_forest | [hlaui0ek](https://wandb.ai/minghui97-personal/nyc_airbnb/runs/hlaui0ek) | trainval_data.csv:v1 | [random_forest_export:v3](https://wandb.ai/minghui97-personal/nyc_airbnb/artifacts/model_export/random_forest_export/v3) |

### Online reproduction

Authenticate with the W&B CLI. Use a fresh project or team for a replay to preserve the recorded aliases. Set WANDB_ENTITY to your team and WANDB_MODE to online. Use a separate file-based MLFLOW_TRACKING_URI. With tag 1.0.0 checked out, run the following from the repository root. Set the reference alias on the first cleaned version and prod on the winning export in W&B at the indicated points.

```bash
mlflow run . --env-manager local -P steps=download,basic_cleaning
# Assign reference before checks.
mlflow run . --env-manager local -P steps=data_check,data_split
mlflow run . --env-manager local -P steps=train_random_forest -P hydra_options="modeling.max_tfidf_features=10 modeling.random_forest.max_features=0.1,0.33,0.5 -m"
# Assign prod by validation MAE before the test.
mlflow run . --env-manager local -P steps=test_regression_model
mlflow run . --env-manager local -P hydra_options=etl.sample=sample2.csv
# After confirming the boundary failure, switch to the patch.
git checkout 1.0.1
mlflow run . --env-manager local -P hydra_options=etl.sample=sample2.csv
```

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

