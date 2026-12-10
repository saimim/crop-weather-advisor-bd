"""Retrain the yield-risk model on the current Parquet data and print accuracy per crop.

    python scripts/train_yield_model.py
"""

import _bootstrap  # noqa: F401

from backend import yield_model

if __name__ == "__main__":
    summary = yield_model.train(verbose=True)
    print(f"\nTrained {len(summary)} crop models -> data/models/yield_model.joblib")
