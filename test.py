"""Tests for pipeline.py using a small made-up WFP/HDX-style table."""
import io

import numpy as np
import pandas as pd

import pipeline as pl


def make_csv():
    rng = np.random.default_rng(0)
    rows = []
    for date in pd.date_range("2018-01-15", "2025-06-15", freq="MS") + pd.Timedelta(days=14):
        rows.append([date, "Banadir", "Mogadishu", "Exchange rate", "LCU", "SOS", 26000 + rng.normal(0, 200), "actual"])
        for market, base in [("Mogadishu", 1.0), ("Baidoa", 1.2)]:
            for item, unit, usd in [("Rice", "KG", 0.8), ("Milk", "L", 0.9)]:
                price = usd * base * (1 + 0.01 * (date.year - 2018)) * rng.uniform(0.95, 1.05)
                rows.append([date, "Banadir", market, item, unit, "SOS", price * 26000, "actual"])
    table = pd.DataFrame(rows, columns=["date", "admin2", "market", "commodity", "unit", "currency", "price", "priceflag"])
    return io.StringIO(table.to_csv(index=False))


def test_pipeline_end_to_end():
    raw = pl.read_price_file(make_csv())
    prices, rates = pl.clean_prices(raw)
    assert set(prices["Unit"]) == {"KG", "L"}
    test_start = pd.Timestamp("2025-01-01")
    prices, _, _, means = pl.convert_to_usd(prices, rates, (test_start - pd.Timedelta(days=1)).to_period("M"))
    assert 0.5 < prices[pl.TARGET].median() < 1.5
    assert 20000 < means["SOS"] < 30000
    split = pl.split_and_clean(prices, test_start)
    assert len(split["test_all"]) > 0
    cv, test, best, settings, _ = pl.train_and_compare(split, tune=False)
    assert {"Rule: Last price", "Random Forest"} <= set(test["Method"])
    assert test["Explanation"].notna().all()
    models, info, items, everything = pl.final_models(split, best, settings, test)
    value, unit = pl.predict_price(models, items, "Banadir", "Mogadishu", "Rice", 7, 2025)
    assert unit == "KG" and 0.3 < value < 2.0
