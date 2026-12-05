"""
Full training pipeline for the Credit Recourse Engine.

Run from the project root:
    python -m backend.scripts.train

Pipeline stages:
    1. Feature engineering (all 6 tables)
    2. Train/val/calibration/test split
    3. Label encoding and feature statistics, fit on train + val only
    4. XGBoost + Optuna hyperparameter search
    5. MAPIE calibration (grey zone)
    6. DiCE setup (counterfactual generator)
    7. Save all artifacts

Expected runtime: 90–180 minutes on a MacBook M-chip.
Held-out AUC and conformal coverage are written to benchmarks/model_eval.json.
"""

import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Make sure the project root is on the path when running as a script
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.classifier import CreditClassifier
from backend.ml.config import (
    ARTIFACTS_DIR,
    CALIBRATION_SIZE,
    DATA_DIR,
    DICE_DATA_PATH,
    DICE_TRAINING_SAMPLE_SIZE,
    FEATURE_NAMES_PATH,
    FEATURE_STATS_PATH,
    HOLDOUT_SIZE,
    LABEL_ENCODERS_PATH,
    MAPIE_PATH,
    MODEL_PATH,
    OPTUNA_STORAGE,
    OPTUNA_TIMEOUT,
    OPTUNA_TRIALS,
    RANDOM_STATE,
    TEST_SIZE,
    TRAINING_SAMPLE_PATH,
)
from backend.ml.counterfactuals import CounterfactualGenerator
from backend.ml.feature_engineering import build_features, encode_categoricals
from backend.ml.grey_zone import GreyZonePredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")


def split_and_fit(X_raw: pd.DataFrame, y: pd.Series) -> dict:
    """Split into train / val / cal / test before any fitting.

    Label encoders and feature statistics are fit on train + val only (the rows the final
    model is trained on). Calibration and test rows are transformed, never fitted on.
    """
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_raw, y, test_size=HOLDOUT_SIZE, stratify=y, random_state=RANDOM_STATE)
    X_rest, X_cal, y_rest, y_cal = train_test_split(
        X_dev, y_dev, test_size=CALIBRATION_SIZE / (1 - HOLDOUT_SIZE), stratify=y_dev,
        random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=TEST_SIZE / (1 - HOLDOUT_SIZE - CALIBRATION_SIZE), stratify=y_rest,
        random_state=RANDOM_STATE)

    fit_rows = pd.concat([X_train, X_val])
    _, encoders = encode_categoricals(fit_rows)

    def prep(X):
        X_enc, _ = encode_categoricals(X, encoders)
        return X_enc.replace([np.inf, -np.inf], np.nan)

    fit_enc = prep(fit_rows)
    feature_stats = {
        "mean": fit_enc.mean().to_dict(),
        "std": fit_enc.std().to_dict(),
        "median": fit_enc.median().to_dict(),
        "min": fit_enc.min().to_dict(),
        "max": fit_enc.max().to_dict(),
    }
    return {
        "train": (prep(X_train), y_train), "val": (prep(X_val), y_val),
        "cal": (prep(X_cal), y_cal), "test": (prep(X_test), y_test),
        "encoders": encoders, "feature_stats": feature_stats,
    }


def evaluate_holdout(model, gzp: GreyZonePredictor, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """AUC and conformal set coverage on rows no fitting step has seen."""
    from sklearn.metrics import roc_auc_score

    proba = model.predict_proba(X_test)[:, 1]
    _, y_psets = gzp.mapie.predict(X_test, alpha=gzp.alpha, include_last_label=True)
    sets = y_psets[:, :, 0]
    covered = sets[np.arange(len(y_test)), y_test.to_numpy().astype(int)]
    sizes = sets.sum(axis=1)
    return {
        "n": int(len(y_test)),
        "auc": float(roc_auc_score(y_test, proba)),
        "set_coverage": float(covered.mean()),
        "target_coverage": float(1 - gzp.alpha),
        "grey_zone_rate": float((sizes == 2).mean()),
        "empty_set_rate": float((sizes == 0).mean()),
    }


def write_eval(val_auc: float, cal_stats: dict, test_eval: dict, parts: dict, started: float) -> None:
    import json
    import platform
    import subprocess
    import time

    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=PROJECT_ROOT).stdout.strip()
    out = {
        "git_rev": rev,
        "python": platform.python_version(),
        "optuna_trials": OPTUNA_TRIALS,
        "split_rows": {k: int(len(parts[k][1])) for k in ("train", "val", "cal", "test")},
        "preprocessing_fit_on": "train + val",
        "optuna_best_val_auc": float(val_auc),
        "calibration": cal_stats,
        "test": test_eval,
        "minutes": round((time.time() - started) / 60, 1),
    }
    path = PROJECT_ROOT / "benchmarks" / "model_eval.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    logger.info(f"Evaluation written → {path}")


def main():
    import time

    started = time.time()
    logger.info("=" * 60)
    logger.info("Credit Recourse Engine — Training Pipeline")
    logger.info("=" * 60)

    # ── Stage 1: Feature engineering ─────────────────────────────────────────
    logger.info("\n[1/6] Building feature matrix…")
    df = build_features(DATA_DIR, split="train", use_supplementary=True)
    logger.info(f"Feature matrix shape: {df.shape}")

    TARGET_COL = "TARGET"
    ID_COL = "SK_ID_CURR"

    y = df[TARGET_COL].copy()
    drop_cols = [TARGET_COL, ID_COL]
    X_raw = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # ── Stages 2-3: Split first, then fit preprocessing on development rows ──
    logger.info("\n[2/6] Splitting, then encoding on training rows only…")
    parts = split_and_fit(X_raw, y)
    X_train, y_train = parts["train"]
    X_val, y_val = parts["val"]
    X_cal, y_cal = parts["cal"]
    X_test, y_test = parts["test"]
    joblib.dump(parts["encoders"], LABEL_ENCODERS_PATH)
    feature_names = list(X_train.columns)
    joblib.dump(feature_names, FEATURE_NAMES_PATH)
    joblib.dump(parts["feature_stats"], FEATURE_STATS_PATH)

    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Cal: {len(X_cal)} | Test: {len(X_test)}")
    logger.info(f"Default rate — train: {y_train.mean():.2%} | val: {y_val.mean():.2%}")

    # ── Stage 4: Train XGBoost + Optuna ──────────────────────────────────────
    logger.info("\n[4/6] Training XGBoost with Optuna…")
    clf = CreditClassifier(random_state=RANDOM_STATE)
    best_auc = clf.train(
        X_train, y_train,
        X_val, y_val,
        n_trials=OPTUNA_TRIALS,
        timeout=OPTUNA_TIMEOUT,
        storage=OPTUNA_STORAGE,
    )
    logger.info(f"Best validation AUC: {best_auc:.4f}")

    clf.save(MODEL_PATH)
    logger.info(f"Model saved → {MODEL_PATH}")

    # ── Stage 5: MAPIE calibration ────────────────────────────────────────────
    logger.info("\n[5/6] Calibrating MAPIE grey zone predictor…")
    gzp = GreyZonePredictor(alpha=0.10, random_state=RANDOM_STATE)
    cal_stats = gzp.calibrate(clf.model, X_cal, y_cal)
    logger.info(f"Grey zone stats: {cal_stats}")
    gzp.save(MAPIE_PATH)
    logger.info(f"MAPIE saved → {MAPIE_PATH}")

    test_eval = evaluate_holdout(clf.model, gzp, X_test, y_test)
    logger.info(f"Held-out test: {test_eval}")
    write_eval(best_auc, cal_stats, test_eval, parts, started)

    # ── Stage 6: DiCE setup ────────────────────────────────────────────────────
    logger.info("\n[6/6] Setting up DiCE counterfactual generator…")

    # Build a training sample with TARGET for DiCE
    sample_idx = X_train.sample(
        n=min(DICE_TRAINING_SAMPLE_SIZE, len(X_train)),
        random_state=RANDOM_STATE,
    ).index
    training_sample = X_train.loc[sample_idx].copy()
    training_sample["TARGET"] = y_train.loc[sample_idx].values

    # Identify continuous features (numeric with > 20 unique values)
    # All features treated as continuous — label-encoded categoricals are
    # numeric post-encoding; DiCE's categorical mode expects original strings.
    continuous_features = [col for col in X_train.columns]

    gen = CounterfactualGenerator()
    gen.setup(
        model=clf.model,
        training_sample=training_sample,
        continuous_features=continuous_features,
        outcome_col="TARGET",
    )
    gen.save(DICE_DATA_PATH)
    joblib.dump(training_sample, TRAINING_SAMPLE_PATH)
    logger.info(f"DiCE generator saved → {DICE_DATA_PATH}")

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info(f"  Validation AUC:    {best_auc:.4f}")
    logger.info(f"  Grey zone rate:    {cal_stats['grey_zone_rate']:.1%}")
    logger.info(f"  Features used:     {len(feature_names)}")
    logger.info(f"  Artifacts in:      {ARTIFACTS_DIR}")
    logger.info("=" * 60)

    if best_auc < 0.78:
        logger.warning(
            "AUC below 0.78 — consider increasing OPTUNA_TRIALS "
            "or checking feature engineering."
        )


if __name__ == "__main__":
    main()
