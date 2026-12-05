"""
Independent review of the conformal decisions by borrower segment, on the held-out test split.

Run from the project root after training (same DATA_DIR and seed as train.py):
    python -m backend.scripts.segment_review

Per segment: n, empirical coverage of the conformal prediction set against the nominal level,
referral rate (grey zone, sent to manual review), deny rate, and, on a random sample of referred
or denied applicants, the share with at least one feasible recourse path from DiCE. Segments
whose coverage is more than 5 points under nominal, or with n < 200, are flagged.

Writes benchmarks/segment_review.json and benchmarks/segment_review.md.
"""

import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.config import DATA_DIR, DICE_DATA_PATH, FEATURE_NAMES_PATH, MAPIE_PATH, RANDOM_STATE
from backend.ml.feature_engineering import build_features
from backend.ml.grey_zone import ZONE_DENY, ZONE_GREY, GreyZonePredictor
from backend.scripts.train import split_and_fit

logger = logging.getLogger("segment_review")
OUT_DIR = PROJECT_ROOT / "benchmarks"
COVERAGE_GAP = 0.05
MIN_N = 200
RECOURSE_SAMPLE = 300


def segments(raw: pd.DataFrame) -> pd.DataFrame:
    """Readable segment labels from the raw (unencoded) application columns."""
    age = -raw["DAYS_BIRTH"] / 365.25
    income = raw["AMT_INCOME_TOTAL"]
    return pd.DataFrame({
        "gender": raw["CODE_GENDER"].astype(str),
        "age_band": pd.cut(age, [0, 30, 45, 60, 200], right=False,
                           labels=["under 30", "30-44", "45-59", "60+"]).astype(str),
        "income_band": pd.cut(income, [0, 100_000, 150_000, 225_000, np.inf], right=False,
                              labels=["under 100k", "100k-150k", "150k-225k", "225k+"]).astype(str),
        "contract_type": raw["NAME_CONTRACT_TYPE"].astype(str),
        "education": raw["NAME_EDUCATION_TYPE"].astype(str),
    }, index=raw.index)


def review_table(seg: pd.DataFrame, covered: np.ndarray, zones: np.ndarray, nominal: float,
                 recourse: pd.Series | None = None) -> list[dict]:
    """One row per (segment column, value). recourse: bool per sampled referred/denied row."""
    frame = seg.assign(covered=covered, referred=zones == ZONE_GREY, denied=zones == ZONE_DENY)
    rows = []
    for col in seg.columns:
        for value, g in frame.groupby(col, observed=True):
            row = {"segment": col, "value": value, "n": int(len(g)),
                   "coverage": float(g["covered"].mean()), "referral_rate": float(g["referred"].mean()),
                   "deny_rate": float(g["denied"].mean())}
            if recourse is not None:
                r = recourse[recourse.index.isin(g.index)]
                row["recourse_n"] = int(len(r))
                row["recourse_share"] = float(r.mean()) if len(r) else None
            flags = []
            if row["coverage"] < nominal - COVERAGE_GAP:
                flags.append("coverage more than 5 pts under nominal")
            if row["n"] < MIN_N:
                flags.append(f"n < {MIN_N}")
            row["flags"] = flags
            rows.append(row)
    return rows


def markdown(rows: list[dict], nominal: float, n_test: int, recourse_n: int) -> str:
    lines = [f"# Segment review (held-out test split, n = {n_test:,})", "",
             f"Nominal coverage {nominal:.0%}. Recourse share is on a random sample of {recourse_n} "
             "referred or denied applicants, so its per-segment n is small.", "",
             "| segment | value | n | coverage | referral rate | deny rate | recourse share (n) | flags |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rec = "–" if r.get("recourse_share") is None else f"{r['recourse_share']:.0%} ({r['recourse_n']})"
        lines.append(f"| {r['segment']} | {r['value']} | {r['n']:,} | {r['coverage']:.3f} | "
                     f"{r['referral_rate']:.1%} | {r['deny_rate']:.1%} | {rec} | {'; '.join(r['flags'])} |")
    return "\n".join(lines) + "\n"


def recourse_sample(X_test: pd.DataFrame, zones: np.ndarray, n: int) -> pd.Series:
    """True when DiCE finds at least one feasible path, for a random sample of referred/denied rows."""
    from backend.ml.counterfactuals import CounterfactualGenerator

    gen = CounterfactualGenerator.load(DICE_DATA_PATH)
    pool = X_test.index[zones != "approve"]
    rng = np.random.default_rng(RANDOM_STATE)
    pick = rng.choice(pool, size=min(n, len(pool)), replace=False)
    found = {}
    for i, idx in enumerate(pick):
        found[idx] = len(gen.generate(X_test.loc[[idx]])) > 0
        if (i + 1) % 25 == 0:
            logger.info(f"recourse {i + 1}/{len(pick)}")
    return pd.Series(found)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    started = time.time()
    df = build_features(DATA_DIR, split="train", use_supplementary=True)
    y = df["TARGET"].copy()
    X_raw = df.drop(columns=[c for c in ("TARGET", "SK_ID_CURR") if c in df.columns])
    parts = split_and_fit(X_raw, y)
    X_test, y_test = parts["test"]
    X_test = X_test[joblib.load(FEATURE_NAMES_PATH)]

    gzp = GreyZonePredictor.load(MAPIE_PATH)
    _, psets = gzp.mapie.predict(X_test, alpha=gzp.alpha, include_last_label=True)
    covered = psets[np.arange(len(y_test)), y_test.to_numpy().astype(int), 0]
    zones = gzp._psets_to_zones(psets)
    nominal = 1 - gzp.alpha

    recourse = recourse_sample(X_test, zones, RECOURSE_SAMPLE)
    rows = review_table(segments(X_raw.loc[X_test.index]), covered, zones, nominal, recourse)
    out = {"split": "held-out test (15%, train.py split_and_fit)", "n_test": int(len(y_test)),
           "nominal_coverage": nominal, "overall_coverage": float(covered.mean()),
           "overall_referral_rate": float((zones == ZONE_GREY).mean()),
           "recourse_sample": int(len(recourse)), "recourse_share_overall": float(recourse.mean()),
           "rows": rows, "minutes": round((time.time() - started) / 60, 1)}
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "segment_review.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "segment_review.md").write_text(markdown(rows, nominal, len(y_test), len(recourse)))
    flagged = [f"{r['segment']}={r['value']}" for r in rows if r["flags"]]
    logger.info(f"coverage {out['overall_coverage']:.3f}; flagged: {flagged or 'none'}")


if __name__ == "__main__":
    main()
