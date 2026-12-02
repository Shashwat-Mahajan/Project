"""
Step 4: measurements -> repair cost estimate
Reads pothole_measurements.json (from 03_measure_pothole.py) and the trained
cost model (cost_model.pkl + feature_columns.pkl), prints a cost range.

Usage:  python 04_estimate_cost.py --location urban --traffic low
"""

import argparse, itertools, json, os
import joblib, numpy as np, pandas as pd

PROJECT_DIR = os.environ.get("POTHOLE_PROJECT_DIR", ".")
MODEL_DIR = os.environ.get("POTHOLE_MODEL_DIR", ".")

# Ranges the cost model was trained on (metres). Outside these, answers are unreliable.
TRAIN_RANGE = {
    "length": (0.15, 3.0),
    "width": (0.05, 2.0),
    "depth": (0.01, 0.15),
}  # must match train_cost_model.py

model = joblib.load(os.path.join(MODEL_DIR, "cost_model.pkl"))
cols = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))


def predict(length, width, depth, area, location, traffic):
    warn = []
    for name, v in (("length", length), ("width", width), ("depth", depth)):
        lo, hi = TRAIN_RANGE[name]
        if not lo <= v <= hi:
            warn.append(f"{name}={v:.3f} m outside trained range {lo}-{hi} m")
            v = min(max(v, lo), hi)
        if name == "length":
            length = v
        if name == "width":
            width = v
        if name == "depth":
            depth = v
    row = pd.DataFrame(
        [
            dict(
                length=length,
                width=width,
                depth=depth,
                area=area,
                location=location,
                traffic=traffic,
            )
        ]
    )
    row = pd.get_dummies(row).reindex(columns=cols, fill_value=0)
    return float(np.exp(model.predict(row))[0]), warn


def estimate_range(r, location, traffic):
    """Cost at best guess, plus min/max over the measurement uncertainty ranges."""
    cm = lambda x: x / 100.0
    L, W = cm(r["length_cm"]), cm(r["width_cm"])
    D = cm(
        r.get("depth_max_cm", r["depth_cm"])
    )  # MAX depth (v2); falls back to mean depth
    A = r["area_cm2"] / 1e4 if "area_cm2" in r else L * W  # REAL area (m2)
    best, warn = predict(L, W, D, A, location, traffic)
    costs = []
    for l, w, d in itertools.product(
        [cm(v) for v in r["length_range_cm"]],
        [cm(v) for v in r["width_range_cm"]],
        [cm(v) for v in r.get("depth_max_range_cm", r["depth_range_cm"])],
    ):
        a = A * (l * w) / (L * W)  # area scales with the length and width uncertainty
        costs.append(predict(l, w, d, a, location, traffic)[0])
    return best, min(costs), max(costs), warn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--location", default="urban", choices=["urban", "rural", "remote"])
    ap.add_argument("--traffic", default="low", choices=["low", "medium", "high"])
    ap.add_argument(
        "--json", default=os.path.join(PROJECT_DIR, "pothole_measurements.json")
    )
    a = ap.parse_args()

    results = json.load(open(a.json))
    tot = [0.0, 0.0, 0.0]
    for i, r in enumerate(results):
        best, lo, hi, warn = estimate_range(r, a.location, a.traffic)
        print(
            f"Pothole {i}: {r['length_cm']:.0f} x {r['width_cm']:.0f} cm (area {r.get('area_cm2', 0):.0f} cm2), max depth {r.get('depth_max_cm', r['depth_cm']):.1f} cm"
            f"  ->  Rs {best:,.0f}  (range Rs {lo:,.0f} - {hi:,.0f})"
        )
        for w in warn:
            print("   WARNING:", w)
        tot = [tot[0] + best, tot[1] + lo, tot[2] + hi]
    print(f"\nTOTAL: Rs {tot[0]:,.0f}  (range Rs {tot[1]:,.0f} - {tot[2]:,.0f})")


if __name__ == "__main__":
    main()
