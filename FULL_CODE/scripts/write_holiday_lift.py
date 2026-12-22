"""Write FULL_CODE/artifacts/holiday_lift.json from holiday_effects analytics."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
FULL_CODE_DIR = SCRIPT_DIR.parent
if str(FULL_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(FULL_CODE_DIR))

import holiday_effects  # noqa: E402

OUT_PATH = FULL_CODE_DIR / "artifacts" / "holiday_lift.json"


def _round_float(val: object, digits: int = 4) -> float:
    num = float(val)
    if num != num:  # NaN check
        raise ValueError(f"Non-finite numeric value encountered: {val!r}")
    return round(num, digits)


def build_payload() -> dict[str, object]:
    lift_df = holiday_effects.lift_table()
    if lift_df.empty:
        raise ValueError("holiday_effects.lift_table() returned an empty table.")

    flags_out: list[dict[str, object]] = []
    flagged_weeks_by_flag: dict[str, int] = {}
    for row in lift_df.to_dict(orient="records"):
        flag = str(row["flag"])
        n_flagged_weeks = int(row["n_flagged_weeks"])
        flagged_weeks_by_flag[flag] = n_flagged_weeks
        flags_out.append(
            {
                "flag": flag,
                "label": str(row["label"]),
                "lift": _round_float(row["lift"]),
                "min_lift": _round_float(row["min_lift"]),
                "max_lift": _round_float(row["max_lift"]),
                "n_subcategories": int(row["n_subcategories"]),
                "n_flagged_weeks": n_flagged_weeks,
            }
        )

    by_subcategory: dict[str, list[dict[str, object]]] = {}
    for flag in holiday_effects.FLAG_COLUMNS:
        sub_df = holiday_effects.lift_by_subcategory(flag)
        if sub_df.empty:
            raise ValueError(f"holiday_effects.lift_by_subcategory({flag!r}) returned an empty table.")
        sub_df = sub_df.dropna(subset=["lift", "mean_flagged", "mean_unflagged"])
        if sub_df.empty:
            raise ValueError(f"holiday_effects.lift_by_subcategory({flag!r}) has no valid lift rows.")
        sub_df = sub_df.sort_values("lift", ascending=False)
        n_weeks = flagged_weeks_by_flag.get(flag, 0)
        by_subcategory[flag] = [
            {
                "sub_category": str(r["sub_category"]),
                "flagged_mean": _round_float(r["mean_flagged"]),
                "unflagged_mean": _round_float(r["mean_unflagged"]),
                "lift": _round_float(r["lift"]),
                "n_flagged_weeks": int(n_weeks),
            }
            for r in sub_df.to_dict(orient="records")
        ]

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "flags": flags_out,
        "by_subcategory": by_subcategory,
    }


def main() -> int:
    try:
        payload = build_payload()
    except FileNotFoundError as exc:
        print(f"error: pack data missing ({exc}); nothing written.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {exc}; nothing written.", file=sys.stderr)
        return 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(payload['flags'])} flags).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
