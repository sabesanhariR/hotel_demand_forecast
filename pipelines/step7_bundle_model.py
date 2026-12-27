import os
import json
import pickle
import platform
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import lightgbm
import sklearn
from helpers import fit_predict, residual_quantiles, predict_bundle
from config import (CACHE_DIR, LOG_DIR, MODEL_DIR, MODEL_NAME, FINAL_TARGET_KIND,
                    SELECTED_FEATURES, CAPACITY_PROXY, LEADS)


def run():
    print("=== Step 7: Bundle Model ===")
    os.makedirs(MODEL_DIR, exist_ok=True)

    features = pd.read_csv(CACHE_DIR + "/features.csv", parse_dates=["stay_date", "snapshot_date"])
    preds = pd.read_csv(CACHE_DIR + "/backtest_predictions.csv", parse_dates=["stay_date"])
    overall = pd.read_csv(LOG_DIR + "/step6_overall.csv").set_index("model")

    # Step 7.1: Final fit on all realised rows
    _, model = fit_predict(features, features, SELECTED_FEATURES, FINAL_TARGET_KIND)
    print(f"[INFO] final model trained on {len(features)} rows")

    # Step 7.2: Interval offsets from backtest residuals
    rq = residual_quantiles(preds, "pred_pickup")
    print(f"[INFO] residual quantiles by lead: {rq}")

    # Step 7.3: Bundle
    bundle = {
        "model": model,
        "features": SELECTED_FEATURES,
        "target_kind": FINAL_TARGET_KIND,
        "capacity": CAPACITY_PROXY,
        "leads": LEADS,
        "residual_quantiles": rq,
        "trained_on": {
            "first_stay_date": str(features["stay_date"].min().date()),
            "last_stay_date": str(features["stay_date"].max().date()),
            "n_rows": int(len(features)),
        },
        "backtest_2017": {m: overall.loc[m, ["mae", "wape", "mape", "bias"]].to_dict()
                          for m in ["pickup", "direct", "pickup_ratio", "same_dow_mean4", "stly"]},
        "versions": {"python": platform.python_version(), "lightgbm": lightgbm.__version__,
                     "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    path = f"{MODEL_DIR}/{MODEL_NAME}.pkl"
    with open(path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[INFO] saved {path} ({os.path.getsize(path) / 1024:.1f} KB)")

    meta = {k: v for k, v in bundle.items() if k != "model"}
    with open(f"{MODEL_DIR}/{MODEL_NAME}_metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    # Step 7.4: Round-trip check, this tests serialisation only (the fit is in-sample)
    with open(path, "rb") as f:
        loaded = pickle.load(f)
    sample = features.tail(60)
    same = np.allclose(predict_bundle(bundle, sample)["pred"], predict_bundle(loaded, sample)["pred"])
    print(f"[CHECK] loaded bundle reproduces in-memory predictions: {same}")
    assert same
    print(predict_bundle(loaded, sample).head().round(1))

    print("[DONE - 200] Model bundle saved.")
    print("=== Step 7 Completed ===")


if __name__ == "__main__":
    run()