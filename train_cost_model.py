"""
Train the pothole repair-cost model (run once, in the SAME environment that will use it).
Cost rule from the Maharashtra PWD SSR 2022-23:
    depth <= 2.5 cm : item 8.08, 20 mm premix carpet, priced per Sqm  -> cost = area x rate
    depth  > 2.5 cm : item 8.06, 75 mm B.M. fill,     priced per Cum  -> cost = area x max(depth, 0.075 m) x rate
adjusted by location and traffic factors (ASSUMPTIONS, not SSR values) and 5% noise.
Features include the REAL area, because potholes fill only ~35-100% of their bounding box.

Usage:  python train_cost_model.py [ssr_all_items.csv]
"""

import sys, os
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error as mape

RATE_8_08, RATE_8_06 = (
    342.0,
    8939.0,
)  # Rs per Sqm / per Cum (SSR 2022-23); overridden by the CSV if present
csv = sys.argv[1] if len(sys.argv) > 1 else "ssr_all_items.csv"
if os.path.isfile(csv):
    df = (
        pd.read_csv(csv, dtype={"item_no": str})
        .drop_duplicates("item_no")
        .set_index("item_no")
    )
    RATE_8_08, RATE_8_06 = float(df.loc["8.08", "completed_rate"]), float(
        df.loc["8.06", "completed_rate"]
    )
print(f"Rates used: 8.08 = Rs {RATE_8_08}/Sqm, 8.06 = Rs {RATE_8_06}/Cum")

rng = np.random.default_rng(42)
N = 30000
length = rng.uniform(0.3, 3.0, N)
width = rng.uniform(0.2, np.minimum(2.0, length))
fill = rng.uniform(0.35, 1.0, N)
area = length * width * fill
depth = rng.uniform(0.01, 0.12, N)
location = rng.choice(["urban", "rural", "remote"], N, p=[0.5, 0.3, 0.2])
traffic = rng.choice(["low", "medium", "high"], N, p=[0.4, 0.4, 0.2])
loc_f = pd.Series(location).map({"urban": 1.0, "rural": 1.05, "remote": 1.12}).values
traf_f = pd.Series(traffic).map({"low": 1.0, "medium": 1.05, "high": 1.10}).values
shallow = depth <= 0.025
qty_cost = np.where(
    shallow, area * RATE_8_08, area * np.maximum(depth, 0.075) * RATE_8_06
)
cost = qty_cost * loc_f * traf_f * rng.normal(1, 0.05, N)

data = pd.DataFrame(
    dict(
        length=length,
        width=width,
        depth=depth,
        area=area,
        location=location,
        traffic=traffic,
    )
)
X = pd.get_dummies(data)
y = np.log(cost)
Xtr, Xte, ytr, yte, btr, bte = train_test_split(
    X, y, qty_cost, test_size=0.2, random_state=42
)
model = RandomForestRegressor(
    n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=42
).fit(Xtr, ytr)
print(
    f"Hold-out error (MAPE): model {mape(np.exp(yte), np.exp(model.predict(Xte)))*100:.1f}%   "
    f"plain SSR formula (no location/traffic) {mape(np.exp(yte), bte)*100:.1f}%"
)
joblib.dump(model, "cost_model.pkl")
joblib.dump(list(X.columns), "feature_columns.pkl")
print("Saved cost_model.pkl and feature_columns.pkl")
