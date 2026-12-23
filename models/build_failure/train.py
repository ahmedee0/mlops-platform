"""Build failure predictor.

Usage:
    python train.py                      # synthetic demo data
    python train.py --data builds.csv    # export from your Jenkins / TravisTorrent
Expected CSV columns: files_changed, lines_added, lines_deleted, author_fail_rate,
hour, touched_tests, prev_build_failed, failed
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.gate import exit_code, log_to_mlflow, promote_if_better  # noqa: E402

from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

FEATURES = ["files_changed", "lines_added", "lines_deleted", "author_fail_rate",
            "hour", "touched_tests", "prev_build_failed"]


def synthetic(n=5000, seed=7):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "files_changed": rng.poisson(5, n) + 1,
        "lines_added": rng.exponential(80, n).round(),
        "lines_deleted": rng.exponential(40, n).round(),
        "author_fail_rate": rng.beta(2, 8, n),
        "hour": rng.integers(0, 24, n),
        "touched_tests": rng.integers(0, 2, n),
        "prev_build_failed": rng.integers(0, 2, n),
    })
    z = (-3 + 0.12 * d.files_changed + 0.004 * d.lines_added + 4 * d.author_fail_rate
         + 1.2 * d.prev_build_failed - 0.5 * d.touched_tests + 0.4 * (d.hour >= 20))
    d["failed"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.data) if args.data else synthetic()
    Xtr, Xte, ytr, yte = train_test_split(df[FEATURES], df["failed"], test_size=0.2,
                                          random_state=0, stratify=df["failed"])
    params = dict(n_estimators=200, max_depth=3, learning_rate=0.08)
    model = GradientBoostingClassifier(**params).fit(Xtr, ytr)
    metrics = {"roc_auc": float(roc_auc_score(yte, model.predict_proba(Xte)[:, 1])),
               "fail_rate": float(df["failed"].mean()), "n_train": int(len(Xtr))}
    print(metrics)
    log_to_mlflow("build_failure", params, metrics)
    return exit_code(promote_if_better("build_failure", model, metrics, "roc_auc",
                                       lower_is_better=False, force=args.force))


if __name__ == "__main__":
    sys.exit(main())
