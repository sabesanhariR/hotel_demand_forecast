import os
import pandas as pd
from helpers import fit_predict, pickup_ratio_baseline
from config import (CACHE_DIR, SELECTED_FEATURES, TEST_START, TEST_END,
                    PURGE_DAYS, DATA_END)

KEEP = ["fold", "n_train", "hotel", "stay_date", "lead", "rooms_occupied", "otb",
        "stly", "same_dow_mean4", "pred_direct", "pred_pickup", "pred_ratio"]


def run():
    print("=== Step 5: Model Training ===")

    features = pd.read_csv(CACHE_DIR + "/features.csv", parse_dates=["stay_date", "snapshot_date"])
    features = features.sort_values(["stay_date", "hotel", "lead"]).reset_index(drop=True)

    out = []
    for start in pd.date_range(TEST_START, TEST_END, freq="MS"):
        end = min(start + pd.offsets.MonthEnd(0), pd.Timestamp(DATA_END))
        cutoff = start - pd.Timedelta(days=PURGE_DAYS)
        train = features[features["stay_date"] < cutoff]
        test = features[(features["stay_date"] >= start) & (features["stay_date"] <= end)].copy()

        test["pred_direct"], _ = fit_predict(train, test, SELECTED_FEATURES, "direct")
        test["pred_pickup"], _ = fit_predict(train, test, SELECTED_FEATURES, "pickup")
        test["pred_ratio"] = pickup_ratio_baseline(train, test)
        test["fold"] = start.strftime("%Y-%m")
        test["n_train"] = len(train)
        out.append(test[KEEP])
        print(f"[INFO] fold {start:%Y-%m}: train {len(train)} rows (< {cutoff.date()}), test {len(test)} rows")

    preds = pd.concat(out, ignore_index=True)
    preds.to_csv(CACHE_DIR + "/backtest_predictions.csv", index=False)
    print(f"[DONE - 200] {len(preds)} predictions saved to {CACHE_DIR}/backtest_predictions.csv")
    print("=== Step 5 Completed ===")


if __name__ == "__main__":
    run()