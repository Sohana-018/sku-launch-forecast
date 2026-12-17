"""Baseline regression tests locking pre-refactor similarity behaviour."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import similarity  # noqa: E402

WEEKS = [f"week_{i}" for i in range(1, 9)]

EXPECTED_CONF_THRESHOLD = 1.2018323786652025

# Captured from the pre-refactor notebook logic on data/sample_sales.csv before creating similarity.py
BASELINE_CASES = [
    {
        "sku": {
            "sku_id": "FIX-01",
            "category": "top",
            "price_band": "mid",
            "brand_tier": "mid",
            "launch_month": 10,
            "marketing": 1,
        },
        "features": [2.0, 0.0, 0.0, 1.5, 1.0, 1.25, 1.0],
        "neighbour_sku_ids": ["SKU-001", "SKU-002", "SKU-003", "SKU-007", "SKU-024"],
        "neighbour_indices": [0, 1, 2, 6, 23],
        "distances": [
            0.0,
            0.033493649053890406,
            1.0005607550403648,
            1.0307764064044151,
            1.1034619048580947,
        ],
        "weights": [
            0.9999999672677746,
            2.985640459187938e-08,
            9.994395255168616e-10,
            9.701424674492324e-10,
            9.062387763084e-10,
        ],
        "blend": [
            114.99999942406018,
            180.99999919568273,
            207.99999898203976,
            193.99999996827327,
            219.99999839909577,
            188.99999860674006,
            160.9999990366599,
            116.99999942155716,
        ],
        "mean_dist": 0.633658543071353,
        "is_low_conf": False,
    },
    {
        "sku": {
            "sku_id": "FIX-02",
            "category": "jeans",
            "price_band": "high",
            "brand_tier": "value",
            "launch_month": 4,
            "marketing": 0,
        },
        "features": [0.0, 0.0, 2.0, 3.0, 0.0, 0.75, 0.0],
        "neighbour_sku_ids": ["SKU-052", "SKU-051", "SKU-036", "SKU-053", "SKU-029"],
        "neighbour_indices": [51, 50, 35, 52, 28],
        "distances": [
            1.0307764064044151,
            1.4361406616345072,
            1.505199322349037,
            1.5206906325745548,
            1.80710403685012,
        ],
        "weights": [
            0.27391347625575446,
            0.1965988125958499,
            0.1875788439542696,
            0.18566797398553106,
            0.15624089320859486,
        ],
        "blend": [
            58.71268496823879,
            83.45988947356994,
            99.54974033392483,
            105.51080739082022,
            98.46106249650227,
            89.18873282517302,
            76.04073239586236,
            66.44046500770263,
        ],
        "mean_dist": 1.459982211962527,
        "is_low_conf": True,
    },
    {
        "sku": {
            "sku_id": "FIX-03",
            "category": "dress",
            "price_band": "low",
            "brand_tier": "premium",
            "launch_month": 6,
            "marketing": 1,
        },
        "features": [0.0, 2.0, 0.0, 0.0, 2.0, 0.875, 1.0],
        "neighbour_sku_ids": ["SKU-008", "SKU-023", "SKU-027", "SKU-012", "SKU-054"],
        "neighbour_indices": [7, 22, 26, 11, 53],
        "distances": [
            1.0,
            1.0,
            1.0307764064044151,
            1.4548630821271558,
            1.5206906325745548,
        ],
        "weights": [
            0.23174496510239762,
            0.23174496510239762,
            0.22482563984724543,
            0.1592898795919808,
            0.15239455035597865,
        ],
        "blend": [
            136.42317286328569,
            190.5760643568753,
            230.01410611754358,
            235.40131795241012,
            225.5172851339126,
            208.85262800968906,
            171.8448743743236,
            150.20524255267443,
        ],
        "mean_dist": 1.2012660242212252,
        "is_low_conf": False,
    },
    {
        "sku": {
            "sku_id": "FIX-04",
            "category": "dress",
            "price_band": "mid",
            "brand_tier": "value",
            "launch_month": 1,
            "marketing": 0,
        },
        "features": [0.0, 2.0, 0.0, 1.5, 0.0, 1.0, 0.0],
        "neighbour_sku_ids": ["SKU-014", "SKU-005", "SKU-018", "SKU-010", "SKU-019"],
        "neighbour_indices": [13, 4, 17, 9, 18],
        "distances": [
            1.0307764064044151,
            1.4361406616345072,
            1.5206906325745548,
            1.80710403685012,
            1.8157298807917437,
        ],
        "weights": [
            0.282991911088111,
            0.20311477352142193,
            0.1918216493187939,
            0.16141925385931002,
            0.1606524122123632,
        ],
        "blend": [
            91.89979184505626,
            135.8356851770285,
            160.04242812225124,
            170.11850850839494,
            160.05283401020327,
            142.6473166666347,
            121.03973795918479,
            100.82840840650971,
        ],
        "mean_dist": 1.5220883236510683,
        "is_low_conf": True,
    },
    {
        "sku": {
            "sku_id": "FIX-05",
            "category": "jeans",
            "price_band": "low",
            "brand_tier": "mid",
            "launch_month": 8,
            "marketing": 1,
        },
        "features": [0.0, 0.0, 2.0, 0.0, 1.0, 1.125, 1.0],
        "neighbour_sku_ids": ["SKU-022", "SKU-035", "SKU-058", "SKU-013", "SKU-047"],
        "neighbour_indices": [21, 34, 57, 12, 46],
        "distances": [
            1.0307764064044151,
            1.0567055350174557,
            1.4142135623730951,
            1.4142135623730951,
            1.4171709185075287,
        ],
        "weights": [
            0.2403529390367188,
            0.23445522954586742,
            0.17518580320955418,
            0.17518580320955418,
            0.17482022499830535,
        ],
        "blend": [
            87.93186471276402,
            124.79352604132977,
            146.19930902676037,
            157.8601014863404,
            147.50126499243393,
            131.0423201171772,
            108.4803744472432,
            98.59692813219931,
        ],
        "mean_dist": 1.2666159969351178,
        "is_low_conf": True,
    },
]

EXPECTED_LOO_FIRST5 = [
    [
        87.21050747794999, 134.94964963988076, 154.52617523580705, 168.56331185474738,
        152.94376563191693, 131.46441585290037, 114.75834843053786, 89.62488377738866,
    ],
    [
        95.35275619505576, 145.2198932915561, 168.07032091428985, 165.70320604994433,
        176.8786408550484, 152.69581651023162, 128.337743148992, 97.76215893963618,
    ],
    [
        74.6624279150529, 109.23767106673762, 129.3035281311953, 135.371268929432,
        130.79891846997907, 114.18079387074819, 97.78212092349003, 76.13169432007925,
    ],
    [
        115.83338166688138, 161.54496395044123, 202.49509015995216, 215.21552938869462,
        192.84647888422, 188.62091768159564, 147.13772274235015, 124.34796014787582,
    ],
    [
        106.93048616418103, 167.4229228435044, 189.55585058725876, 207.99513288204187,
        186.28378496957382, 172.6384235404099, 140.5849416025547, 119.32700170045463,
    ],
]


@pytest.fixture(scope="module")
def sample_pool():
    FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample_sales.csv"
    df = pd.read_csv(FIXTURE)
    pool_features = np.array([similarity.features(r, mode="baseline") for r in df.itertuples()])
    pool_sales = df[WEEKS].to_numpy(dtype=float)
    cat_avg = {
        cat: pool_sales[df["category"].to_numpy() == cat].mean(axis=0)
        for cat in df["category"].unique()
    }
    thresh = similarity.confidence_threshold(pool_features, k=5, mode="baseline")
    return df, pool_features, pool_sales, cat_avg, thresh


@pytest.mark.parametrize("case", BASELINE_CASES, ids=[c["sku"]["sku_id"] for c in BASELINE_CASES])
def test_baseline_neighbours_weights_and_blend(sample_pool, case):
    df, pool_features, pool_sales, cat_avg, thresh = sample_pool
    sku_series = pd.Series(case["sku"])

    vec = similarity.features(sku_series, encoder=None, mode="baseline")
    np.testing.assert_allclose(vec, case["features"], rtol=0.0, atol=1e-12)

    idx, dists = similarity.find_neighbours(vec, pool_features, k=5, mode="baseline")
    assert df.iloc[idx]["sku_id"].tolist() == case["neighbour_sku_ids"]
    assert idx.tolist() == case["neighbour_indices"]
    np.testing.assert_allclose(dists, case["distances"], rtol=0.0, atol=1e-12)

    assert np.isclose(thresh, EXPECTED_CONF_THRESHOLD, rtol=0.0, atol=1e-12)
    is_low_conf, mean_dist, _, _ = similarity.confidence(dists, thresh, mode="baseline")
    assert is_low_conf is case["is_low_conf"]
    assert np.isclose(mean_dist, case["mean_dist"], rtol=0.0, atol=1e-12)

    curve, weights = similarity.blend(
        pool_sales[idx],
        dists,
        eps=1e-9,
        cat_avg=cat_avg[case["sku"]["category"]],
        is_low_conf=is_low_conf,
        mode="baseline",
        return_weights=True,
    )
    np.testing.assert_allclose(weights, case["weights"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(curve, case["blend"], rtol=0.0, atol=1e-12)


def test_baseline_loo_analogue_blends(sample_pool):
    _, pool_features, pool_sales, _, _ = sample_pool
    loo = similarity.analogue_blends(pool_features, pool_sales, mode="baseline")
    np.testing.assert_allclose(loo[:5], EXPECTED_LOO_FIRST5, rtol=0.0, atol=1e-12)


def test_mode_validation():
    sku = BASELINE_CASES[0]["sku"]
    with pytest.raises(ValueError, match="encoder"):
        similarity.features(sku, encoder=None, mode="final")
    with pytest.raises(ValueError):
        similarity.features(sku, encoder=None, mode="invalid")
