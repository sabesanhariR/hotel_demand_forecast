import pandas as pd
import numpy as np
from helpers import residual_quantiles
from config import CACHE_DIR, CAPACITY_PROXY


def run():
    print("=== Step 8: Dashboard Data ===")

    preds = pd.read_csv(CACHE_DIR + "/backtest_predictions.csv", parse_dates=["stay_date"])

    # Same interval offsets as the bundled model (5th and 95th residual percentiles by lead)
    rq = residual_quantiles(preds, "pred_pickup")
    cap = preds["hotel"].map(CAPACITY_PROXY)
    q05 = preds["lead"].map(lambda l: rq[int(l)]["q05"])
    q95 = preds["lead"].map(lambda l: rq[int(l)]["q95"])

    out = preds[["hotel", "stay_date", "lead", "rooms_occupied", "pred_pickup", "pred_ratio"]].copy()
    out["lo"] = np.clip(out["pred_pickup"] + q05, 0, cap)
    out["hi"] = np.clip(out["pred_pickup"] + q95, 0, cap)
    out["error"] = out["pred_pickup"] - out["rooms_occupied"]

    inside = (out["rooms_occupied"] >= out["lo"]) & (out["rooms_occupied"] <= out["hi"])
    print("[INFO] share of actuals inside the band, by lead (in-sample, offsets come from these errors):")
    print(inside.groupby(out["lead"]).mean().round(3))

    out.to_csv(CACHE_DIR + "/dashboard_forecast.csv", index=False)
    print(f"[DONE - 200] {len(out)} rows saved to {CACHE_DIR}/dashboard_forecast.csv")
    print("=== Step 8 Completed ===")


if __name__ == "__main__":
    run()