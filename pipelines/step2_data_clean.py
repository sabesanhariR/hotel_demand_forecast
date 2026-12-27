import os
import pandas as pd
from time import time
from helpers import build_bookings_table, check_cancel_dates, expand_stays, build_daily_demand
from config import CACHE_DIR, LOG_DIR, MIN_NIGHTS


def run():
    print("=== Step 2: Data Cleaning ===")

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # Step 2.1: Load ingested data
    df = pd.read_csv(
        CACHE_DIR + "/raw_with_dates.csv",
        parse_dates=["arrival_date", "booking_date", "reservation_status_date"],
    )
    print(f"[INFO] Loaded {len(df)} rows.")

    # Step 2.2: Bookings table for pace reconstruction (Step 3)
    bookings = build_bookings_table(df)
    check_cancel_dates(bookings)
    bookings.to_csv(CACHE_DIR + "/bookings.csv", index=False)

    # Step 2.3: Realised stays only (not cancelled, at least one night)
    stays = bookings[(bookings["is_canceled"] == 0) & (bookings["total_nights"] >= MIN_NIGHTS)]
    print(f"[INFO] stays kept: {len(stays)} of {len(bookings)} bookings.")

    # Step 2.4: Expand each stay to one row per occupied night
    start_time = time()
    expanded = expand_stays(stays)
    print(f"[TIME] Expansion took {time() - start_time:.2f} seconds. {len(expanded)} room-nights.")

    # Step 2.5: Daily rooms occupied per hotel, trimmed to the valid window
    daily = build_daily_demand(expanded)
    print(daily.groupby("hotel")["rooms_occupied"].describe())
    print(f"[INFO] zero-demand days: {(daily['rooms_occupied'] == 0).sum()}")
    print(f"[INFO] window: {daily['stay_date'].min().date()} to {daily['stay_date'].max().date()}")
    daily.to_csv(CACHE_DIR + "/daily_demand.csv", index=False)

    print(f"[DONE - 200] Cleaned data saved to {CACHE_DIR}")
    print("=== Step 2 Completed ===")


if __name__ == "__main__":
    run()