import os
import pandas as pd
import numpy as np
import holidays
from lightgbm import LGBMRegressor
from sklearn.model_selection import TimeSeriesSplit
from config import EXPECTED_COLUMNS, MONTH_MAP, LEAKAGE_COLUMNS, HOTELS, DATA_START, DATA_END, TRIM_START_DAYS, MIN_NIGHTS, CAPACITY_PROXY, PICKUP_WINDOW, TRAIL_WINDOW, STLY_DAYS, HOLIDAY_COUNTRY, LGBM_PARAMS


def load_raw_bookings(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw file not found at {path}")
    df = pd.read_csv(path)
    print(f"[INFO] Loaded {len(df)} rows and {len(df.columns)} columns from {path}")
    return df


def validate_schema(df):
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    if extra:
        print(f"[WARN] Unexpected extra columns: {extra}")
    unknown_hotels = set(df["hotel"].unique()) - set(HOTELS)
    if unknown_hotels:
        raise ValueError(f"Unknown hotel values: {unknown_hotels}")
    print("[INFO] Schema validated.")


def add_arrival_date(df):
    df = df.copy()
    month_num = df["arrival_date_month"].map(MONTH_MAP)
    if month_num.isna().any():
        raise ValueError("Unmapped values in arrival_date_month")
    df["arrival_date"] = pd.to_datetime(
        dict(
            year=df["arrival_date_year"],
            month=month_num,
            day=df["arrival_date_day_of_month"],
        )
    )
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    return df


def summarise_raw(df):
    lines = []
    lines.append(f"rows: {len(df)}")
    lines.append(f"arrival_date range: {df['arrival_date'].min().date()} to {df['arrival_date'].max().date()}")
    lines.append("rows per hotel:\n" + df["hotel"].value_counts().to_string())
    lines.append(f"cancellation rate: {df['is_canceled'].mean():.3f}")
    lines.append(f"duplicated rows: {df.duplicated().sum()}")
    lines.append("missing values (non-zero only):\n" + df.isna().sum()[df.isna().sum() > 0].to_string())
    lines.append(f"lead_time: min {df['lead_time'].min()}, median {df['lead_time'].median()}, max {df['lead_time'].max()}")
    lines.append("reservation_status counts:\n" + df["reservation_status"].value_counts().to_string())
    lines.append(f"leakage columns present, to be excluded from features: {LEAKAGE_COLUMNS}")
    return "\n\n".join(lines)


def build_bookings_table(df):
    b = df[[
        "hotel", "is_canceled", "lead_time", "arrival_date", "booking_date",
        "stays_in_weekend_nights", "stays_in_week_nights", "reservation_status_date",
    ]].copy()
    b["total_nights"] = b["stays_in_weekend_nights"] + b["stays_in_week_nights"]
    # Used only to reconstruct rooms on the books at a snapshot, never as a model feature
    b["cancel_date"] = b["reservation_status_date"].where(b["is_canceled"] == 1)
    b = b.drop(columns=["reservation_status_date", "stays_in_weekend_nights", "stays_in_week_nights"])
    return b


def check_cancel_dates(b):
    c = b[b["is_canceled"] == 1]
    before_booking = (c["cancel_date"] < c["booking_date"]).sum()
    after_arrival = (c["cancel_date"] > c["arrival_date"]).sum()
    print(f"[INFO] cancelled rows: {len(c)}")
    print(f"[INFO] cancel_date before booking_date: {before_booking}")
    print(f"[INFO] cancel_date after arrival_date: {after_arrival}")
    return before_booking, after_arrival


def expand_stays(stays):
    n = stays["total_nights"].to_numpy()
    idx = np.repeat(np.arange(len(stays)), n)
    offsets = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    out = stays[["hotel", "arrival_date"]].iloc[idx].reset_index(drop=True)
    out["stay_date"] = out["arrival_date"] + pd.to_timedelta(offsets, unit="D")
    return out


def build_daily_demand(expanded):
    start = pd.Timestamp(DATA_START) + pd.Timedelta(days=TRIM_START_DAYS)
    end = pd.Timestamp(DATA_END)
    daily = (expanded.groupby(["hotel", "stay_date"]).size()
             .rename("rooms_occupied").reset_index())
    idx = pd.MultiIndex.from_product(
        [HOTELS, pd.date_range(start, end)], names=["hotel", "stay_date"])
    daily = daily.set_index(["hotel", "stay_date"]).reindex(idx, fill_value=0).reset_index()
    return daily


def expand_nights(bookings):
    b = bookings[bookings["total_nights"] >= MIN_NIGHTS].reset_index(drop=True)
    n = b["total_nights"].to_numpy()
    idx = np.repeat(np.arange(len(b)), n)
    offsets = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    out = b[["hotel", "arrival_date", "booking_date", "cancel_date"]].iloc[idx].reset_index(drop=True)
    out["stay_date"] = out["arrival_date"] + pd.to_timedelta(offsets, unit="D")
    return out


def otb_at_offset(nights, k):
    snap = nights["stay_date"] - pd.Timedelta(days=k)
    booked = nights["booking_date"] <= snap
    cancelled = nights["cancel_date"].notna() & (nights["cancel_date"] <= snap)
    out = pd.DataFrame({
        "hotel": nights["hotel"],
        "stay_date": nights["stay_date"],
        f"otb_{k}": (booked & ~cancelled).astype(int),
        f"canc_{k}": (booked & cancelled).astype(int),
    })
    return out.groupby(["hotel", "stay_date"]).sum()


def build_otb_table(nights, daily, offsets):
    idx = pd.MultiIndex.from_frame(daily[["hotel", "stay_date"]])
    parts = [otb_at_offset(nights, k).reindex(idx, fill_value=0) for k in offsets]
    return pd.concat(parts, axis=1)


def build_features_for_lead(daily, otb_all, lead):
    f = daily.sort_values(["hotel", "stay_date"]).reset_index(drop=True).copy()
    f["lead"] = lead
    f["snapshot_date"] = f["stay_date"] - pd.Timedelta(days=lead)

    o = otb_all.reset_index(drop=True)
    f["otb"] = o[f"otb_{lead}"].to_numpy()
    f["otb_prev"] = o[f"otb_{lead + PICKUP_WINDOW}"].to_numpy()
    f["pickup_7"] = f["otb"] - f["otb_prev"]
    canc = o[f"canc_{lead}"].to_numpy()
    f["canc_share"] = np.where((canc + f["otb"]) > 0, canc / (canc + f["otb"]).replace(0, np.nan), np.nan)
    f["otb_occ"] = f["otb"] / f["hotel"].map(CAPACITY_PROXY)
    f = f.drop(columns=["otb_prev"])

    g = f.groupby("hotel")["rooms_occupied"]
    f["stly"] = g.shift(STLY_DAYS)
    k0 = (lead + 7) // 7
    f["same_dow_mean4"] = pd.concat([g.shift(7 * k) for k in range(k0, k0 + 4)], axis=1).mean(axis=1, skipna=False)
    f["trail28"] = g.transform(lambda s: s.shift(lead + 1).rolling(TRAIL_WINDOW).mean())

    f["hotel_code"] = (f["hotel"] == "City Hotel").astype(int)
    f["dow"] = f["stay_date"].dt.day_of_week
    f["is_sat"] = (f["dow"] == 5).astype(int)
    f["month"] = f["stay_date"].dt.month
    hol = pd.to_datetime(list(holidays.country_holidays(HOLIDAY_COUNTRY, years=[2015, 2016, 2017]).keys()))
    d = f["stay_date"]
    f["is_holiday"] = d.isin(hol).astype(int)
    f["near_holiday"] = (d.isin(hol) | (d + pd.Timedelta(days=1)).isin(hol) | (d - pd.Timedelta(days=1)).isin(hol)).astype(int)
    f["xmas_window"] = (((d.dt.month == 12) & (d.dt.day >= 20)) | ((d.dt.month == 1) & (d.dt.day <= 6))).astype(int)
    return f


def evaluate_feature_set(dev, feats, n_splits, gap):
    rows = []
    for i, (tr, te) in enumerate(TimeSeriesSplit(n_splits=n_splits, gap=gap).split(dev)):
        train, test = dev.iloc[tr], dev.iloc[te]
        model = LGBMRegressor(**LGBM_PARAMS).fit(train[feats], train["rooms_occupied"])
        cap = test["hotel"].map(CAPACITY_PROXY)
        pred = np.minimum(np.maximum(model.predict(test[feats]), 0), cap)
        err = pred - test["rooms_occupied"]
        rows.append({"fold": i, "n_train": len(train), "n_test": len(test),
                     "mae": err.abs().mean(), "bias": err.mean()})
    return pd.DataFrame(rows)


def baseline_mae(dev, col, n_splits, gap):
    rows = []
    for i, (tr, te) in enumerate(TimeSeriesSplit(n_splits=n_splits, gap=gap).split(dev)):
        test = dev.iloc[te]
        test = test[test[col].notna()]
        err = test[col] - test["rooms_occupied"]
        rows.append({"fold": i, "n_test": len(test),
                     "mae": err.abs().mean() if len(test) else np.nan,
                     "bias": err.mean() if len(test) else np.nan})
    return pd.DataFrame(rows)


def fit_predict(train, test, feats, kind):
    y = train["rooms_occupied"] - (train["otb"] if kind == "pickup" else 0)
    model = LGBMRegressor(**LGBM_PARAMS).fit(train[feats], y)
    pred = model.predict(test[feats]) + (test["otb"].to_numpy() if kind == "pickup" else 0)
    cap = test["hotel"].map(CAPACITY_PROXY).to_numpy()
    return np.clip(pred, 0, cap), model


def pickup_ratio_baseline(train, test):
    g = train.groupby(["hotel", "lead"])[["rooms_occupied", "otb"]].sum()
    ratio = (g["rooms_occupied"] / g["otb"]).rename("ratio")
    t = test.join(ratio, on=["hotel", "lead"])
    cap = t["hotel"].map(CAPACITY_PROXY)
    return np.clip(t["otb"] * t["ratio"], 0, cap).to_numpy()


MODEL_COLS = {
    "direct": "pred_direct",
    "pickup": "pred_pickup",
    "pickup_ratio": "pred_ratio",
    "same_dow_mean4": "same_dow_mean4",
    "stly": "stly",
}


def score(df, col):
    err = df[col] - df["rooms_occupied"]
    return pd.Series({
        "n": len(df),
        "mae": err.abs().mean(),
        "rmse": np.sqrt((err ** 2).mean()),
        "mape": (err.abs() / df["rooms_occupied"]).mean() * 100,
        "wape": err.abs().sum() / df["rooms_occupied"].sum() * 100,
        "bias": err.mean(),
    })


def score_table(df, by):
    by = [by] if isinstance(by, str) else list(by)
    rows = []
    for name, col in MODEL_COLS.items():
        for key, g in df.groupby(by):
            key = key if isinstance(key, tuple) else (key,)
            rows.append({**dict(zip(by, key)), "model": name, **score(g, col).to_dict()})
    return pd.DataFrame(rows)


def block_bootstrap_mae_diff(df, col_a, col_b, block=7, n_boot=1000, seed=42):
    diff = (df[col_a] - df["rooms_occupied"]).abs() - (df[col_b] - df["rooms_occupied"]).abs()
    d = diff.groupby(df["stay_date"]).mean().sort_index().to_numpy()
    n = len(d)
    n_blocks = int(np.ceil(n / block))
    starts = np.arange(0, n - block + 1)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        s = rng.choice(starts, n_blocks)
        means.append(np.concatenate([d[i:i + block] for i in s])[:n].mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return d.mean(), lo, hi


def residual_quantiles(preds, col):
    out = {}
    for lead, g in preds.groupby("lead"):
        res = g["rooms_occupied"] - g[col]
        out[int(lead)] = {"q05": float(res.quantile(0.05)), "q95": float(res.quantile(0.95))}
    return out


def predict_bundle(bundle, X):
    pred = bundle["model"].predict(X[bundle["features"]])
    if bundle["target_kind"] == "pickup":
        pred = pred + X["otb"].to_numpy()
    cap = X["hotel"].map(bundle["capacity"]).to_numpy()
    pred = np.clip(pred, 0, cap)
    q = bundle["residual_quantiles"]
    lo = X["lead"].map(lambda l: q[int(l)]["q05"]).to_numpy()
    hi = X["lead"].map(lambda l: q[int(l)]["q95"]).to_numpy()
    return pd.DataFrame({"pred": pred,
                         "lo": np.clip(pred + lo, 0, cap),
                         "hi": np.clip(pred + hi, 0, cap)}, index=X.index)