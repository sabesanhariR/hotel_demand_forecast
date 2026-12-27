import os
from time import time
from helpers import load_raw_bookings, validate_schema, add_arrival_date, summarise_raw
from config import RAW_FILE, CACHE_DIR, LOG_DIR


def run():
    print("=== Step 1: Data Ingestion ===")

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # Step 1.1: Load raw CSV
    start_time = time()
    raw_df = load_raw_bookings(RAW_FILE)
    print(f"[TIME] Loading took {time() - start_time:.2f} seconds.")

    # Step 1.2: Validate schema
    validate_schema(raw_df)

    # Step 1.3: Build arrival_date and booking_date
    df = add_arrival_date(raw_df)

    # Step 1.4: Summarise and save
    summary = summarise_raw(df)
    print(summary)
    with open(LOG_DIR + "/step1_raw_summary.txt", "w") as f:
        f.write(summary)

    df.to_csv(CACHE_DIR + "/raw_with_dates.csv", index=False)
    print(f"[DONE - 200] Ingested data saved to {CACHE_DIR}/raw_with_dates.csv")

    print("=== Step 1 Completed ===")


if __name__ == "__main__":
    run()