import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dates = pd.date_range("2024-01-01", "2026-12-29", freq="D")
t = np.arange(len(dates))
sales = np.maximum(250, 1800 + 0.9*t
    + 120*np.sin(2*np.pi*t/7)
    + 180*np.sin(2*np.pi*t/365.25)
    + rng.normal(0, 85, len(dates)))
pd.DataFrame({"Date": dates, "Sales": np.round(sales, 2)}).to_csv("historical_sales.csv", index=False)
print(f"Created {len(dates)} daily records in historical_sales.csv")
