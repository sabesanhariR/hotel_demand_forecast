from dotenv import load_dotenv

load_dotenv()

INPUT_DIR = "./input_files"
OUTPUT_DIR = "./output_files"
CACHE_DIR = f"{OUTPUT_DIR}/cache"
LOG_DIR = f"{OUTPUT_DIR}/logs"
MODEL_DIR = f"{OUTPUT_DIR}/models"

RAW_FILE = f"{INPUT_DIR}/hotel_bookings.csv"
RANDOM_STATE = 20

EXPECTED_COLUMNS = [
    "hotel", "is_canceled", "lead_time", "arrival_date_year",
    "arrival_date_month", "arrival_date_week_number",
    "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "meal",
    "country", "market_segment", "distribution_channel",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type",
    "assigned_room_type", "booking_changes", "deposit_type", "agent",
    "company", "days_in_waiting_list", "customer_type", "adr",
    "required_car_parking_spaces", "total_of_special_requests",
    "reservation_status", "reservation_status_date",
]

# Known only after the booking outcome, so they leak the target
LEAKAGE_COLUMNS = ["reservation_status", "reservation_status_date"]

HOTELS = ["Resort Hotel", "City Hotel"]

MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5,
    "June": 6, "July": 7, "August": 8, "September": 9, "October": 10,
    "November": 11, "December": 12,
}

DATA_START = "2015-07-01"
DATA_END = "2017-08-31"
TRIM_START_DAYS = 14
MIN_NIGHTS = 1

# Observed maximum rooms occupied, used as a stand-in for capacity
CAPACITY_PROXY = {"City Hotel": 226, "Resort Hotel": 187}

LEADS = [7, 30, 60]
PICKUP_WINDOW = 7
TRAIL_WINDOW = 28
STLY_DAYS = 364
HOLIDAY_COUNTRY = "PT"

DEV_END = "2016-11-02"
INNER_SPLITS = 3
INNER_GAP_ROWS = 360  # 60 days x 6 rows per stay date

FEATURE_GROUPS = {
    "base": ["otb", "lead", "hotel_code", "dow", "month"],
    "pace": ["pickup_7", "canc_share", "otb_occ"],
    "history": ["trail28", "same_dow_mean4", "stly"],
    "calendar": ["is_sat", "is_holiday", "near_holiday", "xmas_window"],
}

LGBM_PARAMS = dict(
    n_estimators=300, learning_rate=0.05, num_leaves=15,
    min_child_samples=20, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1,
)

SELECTED_FEATURES = [
    "otb", "lead", "hotel_code", "dow", "month",
    "pickup_7", "canc_share", "otb_occ",
    "trail28",
    "is_sat", "is_holiday", "xmas_window",
]

TEST_START = "2017-01-01"
TEST_END = "2017-08-31"
PURGE_DAYS = 60

FIG_DIR = f"{OUTPUT_DIR}/figures"

MODEL_NAME = "hotel_demand_pickup_lgbm"
FINAL_TARGET_KIND = "pickup"