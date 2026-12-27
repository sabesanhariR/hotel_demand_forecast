import os
import pandas as pd
from time import time
from helpers import expand_nights, build_otb_table, build_features_for_lead
from config import CACHE_DIR, LOG_DIR, LEADS, PICKUP_WINDOW


def run():
    print("=== Step 3: Feature Engineering ===")

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # Step 3.1: Load bookings and daily demand
    bookings = pd.read_csv(CACHE_DIR + "/bookings.csv",
                           parse_dates=["arrival_date", "booking_date", "cancel_date"])
    daily = pd.read_csv(CACHE_DIR + "/daily_demand.csv", parse_dates=["stay_date"])
    daily = daily.sort_values(["hotel", "stay_date"]).reset_index(drop=True)

    # Step 3.2: Net rooms on the books at each snapshot offset
    start_time = time()
    nights = expand_nights(bookings)
    offsets = sorted(set([0] + LEADS + [l + PICKUP_WINDOW for l in LEADS]))
    otb_all = build_otb_table(nights, daily, offsets)
    print(f"[TIME] OTB reconstruction took {time() - start_time:.2f} seconds. Offsets: {offsets}")

    # Step 3.3: Sanity check, books on the stay date equal realised occupancy
    mismatch = (otb_all["otb_0"].to_numpy() != daily["rooms_occupied"].to_numpy()).sum()
    print(f"[CHECK] rows where otb_0 != rooms_occupied: {mismatch}")
    assert mismatch == 0, "Pace reconstruction does not reproduce realised demand"

    # Step 3.4: Features per lead
    frames = [build_features_for_lead(daily, otb_all, lead) for lead in LEADS]
    features = pd.concat(frames, ignore_index=True)
    print(f"[INFO] features: {features.shape[0]} rows, {features.shape[1]} columns")
    print("[INFO] missing values:\n" + features.isna().sum()[features.isna().sum() > 0].to_string())

    # Step 3.5: How complete are the books at each lead
    features["books_ratio"] = features["otb"] / features["rooms_occupied"]
    summary = features.groupby(["hotel", "lead"])["books_ratio"].describe()[["mean", "25%", "50%", "75%"]]
    print(summary.round(3))
    features = features.drop(columns=["books_ratio"])

    features.to_csv(CACHE_DIR + "/features.csv", index=False)
    print(f"[DONE - 200] Features saved to {CACHE_DIR}/features.csv")
    print("=== Step 3 Completed ===")


if __name__ == "__main__":
    run()