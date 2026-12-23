"""Shared helpers: promotion gate, artifact saving and MLflow logging.

A freshly trained model is only promoted (written to ARTIFACTS_DIR) when it
beats the model that is currently deployed (champion/challenger gate).
"""
import json
import os
import sys
from pathlib import Path

import joblib

ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))


def log_to_mlflow(model_name: str, params: dict, metrics: dict) -> None:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(model_name)
        with mlflow.start_run():
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
    except Exception as exc:  # never fail training because tracking is down
        print(f"[warn] MLflow logging skipped: {exc}")


def promote_if_better(model_name, model, metrics, key, lower_is_better, force=False):
    """Save `model` if metrics[key] beats the current champion. Returns True if promoted."""
    out_dir = ARTIFACTS_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"

    better = True
    if metrics_path.exists() and not force:
        old = json.loads(metrics_path.read_text())[key]
        new = metrics[key]
        better = new < old if lower_is_better else new > old
        print(f"[gate] champion {key}={old:.4f} challenger {key}={new:.4f} -> "
              f"{'PROMOTE' if better else 'REJECT'}")

    if better:
        joblib.dump(model, out_dir / "model.joblib")
        metrics_path.write_text(json.dumps(metrics, indent=2))
    return better


def exit_code(promoted: bool) -> int:
    """Jenkins reads this: 0 = promoted, 2 = rejected by the gate (unstable build)."""
    return 0 if promoted else 2


def run(main):
    sys.exit(main())
