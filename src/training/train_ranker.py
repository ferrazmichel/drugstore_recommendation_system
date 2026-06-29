"""
Ranking model training pipeline with MLflow tracking
for the drugstore product recommendation system.
"""
import argparse
import yaml
import pandas as pd
import numpy as np
import mlflow
from typing import Dict, Any

from src.models.ranker import RecommendationRanker, RankerConfig


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def prepare_ranking_data(config: Dict[str, Any]) -> tuple:
    """
    Load and prepare ranking training data.

    In production, this reads from Databricks feature tables.
    Returns train/val splits with features, labels, and query groups.

    Labels for drugstore e-commerce:
    - 0: No interaction
    - 1: Product view
    - 2: Add to cart
    - 3: Purchase
    - 4: Repeat purchase (replenishment)
    """
    # Placeholder: In production, load from Spark/Databricks
    # train_df = spark.read.table(config["features"]["training_table"]).toPandas()

    print("Loading ranking training data from feature store...")

    # The actual implementation would:
    # 1. Read candidate pairs (user, product) with labels from interaction logs
    # 2. Join with customer features from feature store
    # 3. Join with product features from feature store
    # 4. Add two-tower scores from pre-computed embeddings
    # 5. Add contextual features (time, season, etc.)
    # 6. Compute cross-features (category match, replenishment, complementary)
    # 7. Split by date for temporal validation

    return None, None, None, None, None, None


def main(config_path: str):
    config = load_config(config_path)

    ranker_config = RankerConfig(
        objective=config["model"]["objective"],
        metric=config["model"]["metric"],
        ndcg_eval_at=config["model"]["ndcg_eval_at"],
        num_leaves=config["model"]["num_leaves"],
        learning_rate=config["model"]["learning_rate"],
        n_estimators=config["model"]["n_estimators"],
        min_child_samples=config["model"]["min_child_samples"],
        subsample=config["model"]["subsample"],
        colsample_bytree=config["model"]["colsample_bytree"],
    )

    ranker = RecommendationRanker(ranker_config)

    # Load data
    train_df, train_labels, train_groups, val_df, val_labels, val_groups = (
        prepare_ranking_data(config)
    )

    # Train with MLflow tracking
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run():
        mlflow.log_params({
            "objective": ranker_config.objective,
            "num_leaves": ranker_config.num_leaves,
            "learning_rate": ranker_config.learning_rate,
            "n_estimators": ranker_config.n_estimators,
        })

        if train_df is not None:
            metrics = ranker.train(
                train_df, train_labels, train_groups,
                val_df, val_labels, val_groups,
            )

            mlflow.log_metrics(metrics)

            # Log feature importance
            importance = ranker.get_feature_importance()
            importance.to_csv("/tmp/feature_importance.csv", index=False)
            mlflow.log_artifact("/tmp/feature_importance.csv")

            # Save model
            ranker.save("/tmp/ranker_model.lgb")
            mlflow.log_artifact("/tmp/ranker_model.lgb")

            print(f"Training complete. Metrics: {metrics}")
        else:
            print("No training data available (demo mode).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
