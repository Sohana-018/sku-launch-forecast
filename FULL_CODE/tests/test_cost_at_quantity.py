"""Tests for decision.cost_at_quantity and its piecewise-linear CDF."""

from __future__ import annotations

import numpy as np
import pytest

from config import CO, CU
from decision import CRITICAL_RATIO, buy_from_band, cost_at_quantity, demand_cdf


def _mean_demand(p10: float, p50: float, p90: float) -> float:
    return 0.3 * p10 + 0.4 * p50 + 0.3 * p90


def test_qty_zero_and_negative_equal_all_shortfall():
    p10, p50, p90 = 100.0, 200.0, 350.0
    mean_d = _mean_demand(p10, p50, p90)

    for qty in (0, -25):
        res = cost_at_quantity(qty, p10, p50, p90)
        assert set(res) == {
            "expected_cost",
            "stockout_cost",
            "leftover_cost",
            "expected_shortfall",
            "expected_leftover",
        }
        assert res["leftover_cost"] == 0.0
        assert res["expected_leftover"] == 0.0
        assert res["expected_shortfall"] == pytest.approx(mean_d)
        assert res["stockout_cost"] == pytest.approx(CU * mean_d)
        assert res["expected_cost"] == pytest.approx(CU * mean_d)


def test_very_large_qty_is_all_leftover():
    p10, p50, p90 = 120.0, 250.0, 480.0
    mean_d = _mean_demand(p10, p50, p90)
    big_qty = 10_000.0

    res = cost_at_quantity(big_qty, p10, p50, p90)
    assert res["expected_shortfall"] == 0.0
    assert res["stockout_cost"] == 0.0
    assert res["expected_leftover"] == pytest.approx(big_qty - mean_d)
    assert res["leftover_cost"] == pytest.approx(CO * (big_qty - mean_d))
    assert res["expected_cost"] == pytest.approx(CO * (big_qty - mean_d))


def test_cost_minimised_near_critical_ratio_quantity():
    p10, p50, p90 = 100.0, 200.0, 300.0
    # Exact analytical optimum satisfies F(q*) = CRITICAL_RATIO = CU / (CU + CO).
    q_opt = p50 + ((CRITICAL_RATIO - 0.5) / 0.4) * (p90 - p50)
    q_band = float(buy_from_band(p10, p90, ratio=CRITICAL_RATIO))

    grid = np.linspace(50.0, 350.0, 601)
    costs = [cost_at_quantity(q, p10, p50, p90)["expected_cost"] for q in grid]
    q_grid_min = float(grid[int(np.argmin(costs))])

    assert abs(q_grid_min - q_opt) <= 0.5
    assert abs(q_grid_min - q_band) <= 15.0
    assert cost_at_quantity(q_opt, p10, p50, p90)["expected_cost"] <= cost_at_quantity(q_band, p10, p50, p90)["expected_cost"]


def test_monotone_on_each_side_of_minimum():
    p10, p50, p90 = 80.0, 190.0, 340.0
    q_opt = p50 + ((CRITICAL_RATIO - 0.5) / 0.4) * (p90 - p50)

    left_qs = np.linspace(0.0, q_opt, 40)
    left_costs = [cost_at_quantity(float(q), p10, p50, p90)["expected_cost"] for q in left_qs]
    assert all(left_costs[i] >= left_costs[i + 1] for i in range(len(left_costs) - 1))

    right_qs = np.linspace(q_opt, 500.0, 40)
    right_costs = [cost_at_quantity(float(q), p10, p50, p90)["expected_cost"] for q in right_qs]
    assert all(right_costs[i] <= right_costs[i + 1] for i in range(len(right_costs) - 1))


def test_piecewise_cdf_never_decreases_and_degenerate_band():
    for p10, p50, p90 in (
        (100.0, 200.0, 350.0),
        (150.0, 150.0, 300.0),
        (100.0, 250.0, 250.0),
        (200.0, 200.0, 200.0),
    ):
        xs = np.linspace(-10.0, 400.0, 500)
        vals = [demand_cdf(float(x), p10, p50, p90) for x in xs]
        assert all(0.0 <= v <= 1.0 for v in vals)
        assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))

    # p10 == p90 deterministic band
    res_below = cost_at_quantity(150.0, 200.0, 200.0, 200.0)
    assert res_below["expected_shortfall"] == 50.0
    assert res_below["expected_leftover"] == 0.0

    res_exact = cost_at_quantity(200.0, 200.0, 200.0, 200.0)
    assert res_exact["expected_cost"] == 0.0

    res_above = cost_at_quantity(240.0, 200.0, 200.0, 200.0)
    assert res_above["expected_shortfall"] == 0.0
    assert res_above["expected_leftover"] == 40.0
