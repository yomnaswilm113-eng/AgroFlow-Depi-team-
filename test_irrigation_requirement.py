from __future__ import annotations
import json, subprocess, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import irrigation_requirement as m


def test_daily_aggregation_and_requirement():
    daily = m.daily_from_hourly(pd.read_csv(m.DATA, nrows=48 * 3))
    assert {"et0", "rain", "sm0"} <= set(daily.columns)
    assert m.requirement(5.0, 0.0, 0.2, 0.1, 0.12) == 5.0 * m.KC
    assert m.requirement(1.0, 10.0, 0.2, 0.1, 0.12) == 0.0   # rain covers demand


def test_cli_rejects_bad_input():
    r = subprocess.run([sys.executable, str(ROOT / "ml/irrigation_requirement.py"), "predict", "--input", "{}"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "invalid input" in r.stderr
