"""AppTest checks for the Holiday impact tab (ui_holidays.render_holiday_tab)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.pack_guard import resolve_pack_or_skip  # noqa: E402

SCRIPT = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
from ui_holidays import render_holiday_tab
render_holiday_tab()
"""
RAW_NAMES = ("_flag", "lift_")


def _run(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.chdir(ROOT)
    at = AppTest.from_string(SCRIPT, default_timeout=120)
    at.run()
    return at


def _visible_text(at: AppTest) -> list[str]:
    texts = [
        *(str(x.value) for x in at.markdown),
        *(str(x.value) for x in at.info),
        *(str(x.value) for x in at.caption),
        *(str(w.label) for w in at.selectbox),
        *(str(opt) for w in at.selectbox for opt in w.options),
    ]
    for frame in at.dataframe:
        df = frame.value
        texts.extend(str(c) for c in df.columns)
        texts.extend(str(v) for v in df.astype(str).to_numpy().ravel())
    return texts


def test_holiday_tab_with_pack_shows_plain_lift_table(monkeypatch: pytest.MonkeyPatch):
    pack = resolve_pack_or_skip()
    monkeypatch.setenv("R4_DATA", str(pack))
    at = _run(monkeypatch)
    assert not at.exception, at.exception
    assert not at.info, [i.value for i in at.info]
    lift_df = at.dataframe[0].value
    assert list(lift_df.columns) == ["Holiday", "Extra sales (%)", "Weeks seen", "Range across sub-categories"]
    assert "Diwali" in set(lift_df["Holiday"])
    assert any("How holidays change sales" in str(m.value) for m in at.markdown)
    assert len(at.dataframe) == 2
    calendar = at.dataframe[1].value
    assert list(calendar.columns) == ["Week starting", "Holidays"] and len(calendar) > 0
    assert calendar["Week starting"].iloc[0] == "06 Jul 2026"  # earliest new-product launch
    assert calendar["Week starting"].iloc[-1] in ("21 Dec 2026", "28 Dec 2026")
    assert "Diwali" in " ".join(calendar["Holidays"])
    named_weeks = [h for h in calendar["Holidays"] if "National holiday" in h]
    assert all(h == "National holiday" for h in named_weeks)  # never beside a named holiday
    assert at.get("vega_lite_chart")  # sub-category bar chart
    leaks = [t for t in _visible_text(at) if any(raw in t for raw in RAW_NAMES)]
    assert not leaks, leaks


def test_holiday_tab_without_pack_shows_info(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("R4_DATA", str(tmp_path))  # empty folder
    at = _run(monkeypatch)
    assert not at.exception, at.exception
    assert [i.value for i in at.info] == ["Holiday analysis needs the data pack (pack/data)."]
