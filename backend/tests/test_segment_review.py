import numpy as np
import pandas as pd

from backend.ml.grey_zone import ZONE_APPROVE, ZONE_DENY, ZONE_GREY
from backend.scripts.segment_review import markdown, review_table, segments


def test_segments_bands_raw_columns():
    raw = pd.DataFrame({"DAYS_BIRTH": [-365.25 * 25, -365.25 * 50], "AMT_INCOME_TOTAL": [90_000, 300_000],
                        "CODE_GENDER": ["F", "M"], "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
                        "NAME_EDUCATION_TYPE": ["Higher education", "Secondary / secondary special"]})
    s = segments(raw)
    assert list(s["age_band"]) == ["under 30", "45-59"]
    assert list(s["income_band"]) == ["under 100k", "225k+"]


def test_review_table_flags_low_coverage_and_small_segments():
    n = 600
    seg = pd.DataFrame({"gender": ["F"] * 400 + ["M"] * 100 + ["X"] * 100})
    covered = np.r_[np.ones(400, bool), np.r_[np.ones(80, bool), np.zeros(20, bool)], np.ones(100, bool)]
    zones = np.array([ZONE_GREY] * 100 + [ZONE_APPROVE] * 300 + [ZONE_DENY] * 200)
    recourse = pd.Series([True, False, True], index=[0, 1, 450])
    rows = {r["value"]: r for r in review_table(seg, covered, zones, 0.9, recourse)}
    assert rows["F"]["coverage"] == 1.0 and rows["F"]["referral_rate"] == 0.25 and rows["F"]["flags"] == []
    assert rows["M"]["coverage"] == 0.8
    assert "coverage more than 5 pts under nominal" in rows["M"]["flags"] and "n < 200" in rows["M"]["flags"]
    assert rows["F"]["recourse_n"] == 2 and rows["F"]["recourse_share"] == 0.5
    assert rows["X"]["recourse_share"] is None
    assert "| gender | M | 100 | 0.800 |" in markdown(list(rows.values()), 0.9, n, 3)
