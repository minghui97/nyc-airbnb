#!/usr/bin/env python
"""Download a W&B artifact, perform basic cleaning, and log the result."""

import argparse
import logging

import pandas as pd
import wandb
from wandb_utils.log_artifact import fetch, log_artifact


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):
    run = wandb.init(job_type="basic_cleaning")
    run.config.update(args)

    logger.info("Reading %s", args.input_artifact)
    frame = pd.read_csv(fetch(run, args.input_artifact))
    df = frame.loc[frame.price.between(args.min_price, args.max_price)].copy()
    logger.info("Price filter kept %d of %d rows", len(df), len(frame))
    df["last_review"] = pd.to_datetime(df.last_review)
    logger.info("Parsed last_review, retaining %d missing dates", df.last_review.isna().sum())
    inside = df.longitude.between(-74.25, -73.50) & df.latitude.between(40.5, 41.2)
    logger.info("Excluded %d listings outside the NYC rectangle", (~inside).sum())
    df = df.loc[inside].copy()
    logger.info("Saving and logging %s", args.output_artifact)
    df.to_csv(args.output_artifact, index=False)
    log_artifact(args.output_artifact, args.output_type, args.output_description,
                 args.output_artifact, run)
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help='Raw artifact including alias',
        required=True,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        help='Clean CSV artifact name',
        required=True,
    )
    parser.add_argument(
        "--output_type",
        type=str,
        help='Output artifact type',
        required=True,
    )
    parser.add_argument(
        "--output_description",
        type=str,
        help='Cleaning description',
        required=True,
    )
    parser.add_argument(
        "--min_price",
        type=float,
        help='Inclusive minimum nightly price in USD',
        required=True,
    )
    parser.add_argument(
        "--max_price",
        type=float,
        help='Inclusive maximum nightly price in USD',
        required=True,
    )

    args = parser.parse_args()
    go(args)
