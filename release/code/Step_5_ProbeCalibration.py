"""
Review round 3, item 3: calibrate the 0.90 shortcut threshold.

Two questions:

  (a) NEGATIVE CONTROL - does the image probe return ~0.50 when class labels are
      permuted? If not, the probe is not calibrated.

  (b) POSITIVE CONTROL / DOSE-RESPONSE - how large must a synthetic acquisition
      artefact be before the probe crosses 0.90? Starting from a collection with a
      clean geometry profile, we inject a class-conditional distortion of magnitude
      delta and measure the probe. The delta at which the curve crosses 0.90 is the
      effect size the threshold corresponds to.

Two artefact families are injected:
    geometry  : class-1 images recorded at width/height x (1+delta)
    intensity : class-1 images recorded at mean brightness + delta*255

These are injected into the FEATURE matrix, which is exactly equivalent to producing
the images with a different device/rendering pipeline - the acquisition artefact the
probe is designed to detect.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

WORKS = Path(__file__).resolve().parent
ATLAS = WORKS / "atlas"
CACHE = ATLAS / "image_features.csv"

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

GEOM = ["width", "height", "aspect_ratio", "file_size_kb"]
INTEN = ["mean_r", "mean_g", "mean_b", "std_brightness", "corner_mean", "corner_minus_center"]

CLF = lambda: ExtraTreesClassifier(max_depth=5, n_estimators=200, random_state=0)
CV = lambda: StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def auroc(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2 or len(y) < 40:
        return None
    scoring = "roc_auc" if len(np.unique(y)) == 2 else "roc_auc_ovr"
    try:
        s = cross_val_score(CLF(), X, y, cv=CV(), scoring=scoring)
        return round(float(np.mean(s)), 4), round(float(np.std(s)), 4)
    except Exception:
        return None


def main():
    df = pd.read_csv(CACHE)
    print(f"feature cache: {len(df)} rows, datasets: {sorted(df.dataset.unique())}\n")

    report = {}

    # ---------------------------------------------------------------- (a) negative control
    print("=== (a) NEGATIVE CONTROL: permuted labels ===")
    rng = np.random.default_rng(0)
    for name, g in df.groupby("dataset"):
        y = g["label"].values
        if len(np.unique(y)) < 2:
            continue
        yp = rng.permutation(y)
        r = auroc(g[GEOM + INTEN].values, yp)
        base = auroc(g[GEOM + INTEN].values, y)
        report.setdefault(name, {})["label_shuffle"] = r
        report[name]["observed"] = base
        print(f"  {name:20} observed={base[0] if base else '-':>6}  shuffled={r[0] if r else '-':>6}")

    # ---------------------------------------------------------------- (b) dose-response
    # pick the collection with the cleanest geometry profile as the substrate
    geo0 = {}
    for name, g in df.groupby("dataset"):
        y = g["label"].values
        if len(np.unique(y)) < 2:
            continue
        r = auroc(g[GEOM].values, y)
        if r:
            geo0[name] = r[0]
    substrate = min(geo0, key=geo0.get)
    print(f"\n=== (b) DOSE-RESPONSE on '{substrate}' (cleanest geometry, geo AUC {geo0[substrate]}) ===")

    g = df[df.dataset == substrate].copy()
    y = g["label"].values
    deltas = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80]

    for family, cols, mutate in (
        ("geometry", GEOM, lambda X, d, m: np.column_stack([
            X[:, 0] * np.where(m, 1 + d, 1.0),          # width
            X[:, 1] * np.where(m, 1 + d, 1.0),          # height
            X[:, 2],                                    # aspect_ratio unchanged
            X[:, 3],                                    # file_size unchanged
        ])),
        ("intensity", INTEN, lambda X, d, m: np.column_stack([
            X[:, i] + np.where(m, d * 255.0, 0.0) for i in range(len(INTEN))
        ])),
    ):
        X0 = g[cols].values.astype(float)
        m1 = (y == 1)
        print(f"\n  [{family}]  delta -> probe AUC")
        curve = []
        for d in deltas:
            Xd = mutate(X0, d, m1)
            r = auroc(Xd, y)
            curve.append({"delta": d, "auroc": r[0] if r else None, "sd": r[1] if r else None})
            print(f"     delta={d:<5} AUC={r[0] if r else '-':>6}  sd={r[1] if r else '-'}")
        cross = next((c["delta"] for c in curve if (c["auroc"] or 0) >= 0.90), None)
        report.setdefault(substrate, {})[f"dose_response_{family}"] = curve
        report[substrate][f"delta_crossing_0.90_{family}"] = cross
        print(f"     -> crosses 0.90 at delta = {cross}")

    (ATLAS / "atlas_probe_calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nwrote atlas_probe_calibration.json")


if __name__ == "__main__":
    main()
