import os
import pandas as pd
from itertools import combinations
from lightgbm import LGBMRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
from helpers import evaluate_feature_set, baseline_mae
from config import (CACHE_DIR, LOG_DIR, DEV_END, INNER_SPLITS, INNER_GAP_ROWS,
                    FEATURE_GROUPS, LGBM_PARAMS, CAPACITY_PROXY)


def run():
    print("=== Step 4: Feature Selection ===")
    os.makedirs(LOG_DIR, exist_ok=True)

    # Step 4.1: Dev set only, the test period is never touched here
    features = pd.read_csv(CACHE_DIR + "/features.csv", parse_dates=["stay_date", "snapshot_date"])
    dev = features[features["stay_date"] < pd.Timestamp(DEV_END)]
    dev = dev.sort_values(["stay_date", "hotel", "lead"]).reset_index(drop=True)
    assert dev["stay_date"].max() < pd.Timestamp(DEV_END)
    print(f"[INFO] dev rows: {len(dev)}, {dev['stay_date'].min().date()} to {dev['stay_date'].max().date()}")

    all_feats = [f for g in FEATURE_GROUPS.values() for f in g]

    # Step 4.2: Redundancy check, Spearman correlation above 0.95
    corr = dev[all_feats].corr(method="spearman")
    pairs = [(a, b, round(corr.loc[a, b], 3)) for a, b in combinations(all_feats, 2) if abs(corr.loc[a, b]) > 0.95]
    print(f"[INFO] highly correlated pairs: {pairs}")

    # Step 4.3: Group ablation with inner time-series CV
    sets = {
        "base": FEATURE_GROUPS["base"],
        "base+pace": FEATURE_GROUPS["base"] + FEATURE_GROUPS["pace"],
        "base+pace+history": FEATURE_GROUPS["base"] + FEATURE_GROUPS["pace"] + FEATURE_GROUPS["history"],
        "base+pace+calendar": FEATURE_GROUPS["base"] + FEATURE_GROUPS["pace"] + FEATURE_GROUPS["calendar"],
        "all": all_feats,
        "all_minus_stly": [f for f in all_feats if f != "stly"],
    }
    results = []
    for name, feats in sets.items():
        res = evaluate_feature_set(dev, feats, INNER_SPLITS, INNER_GAP_ROWS)
        res["set"] = name
        results.append(res)
    results = pd.concat(results)
    print(results.pivot(index="set", columns="fold", values="mae").round(2))
    print(results.pivot(index="set", columns="fold", values="bias").round(2))
    print(results[results["set"] == "all"][["fold", "n_train", "n_test"]])

    # Step 4.4: Baselines on the same inner test rows
    for col in ["same_dow_mean4", "stly"]:
        print(f"[BASELINE] {col}")
        print(baseline_mae(dev, col, INNER_SPLITS, INNER_GAP_ROWS).round(2))

    # Step 4.5: Permutation importance on the last inner fold
    tr, te = list(TimeSeriesSplit(n_splits=INNER_SPLITS, gap=INNER_GAP_ROWS).split(dev))[-1]
    train, test = dev.iloc[tr], dev.iloc[te]
    model = LGBMRegressor(**LGBM_PARAMS).fit(train[all_feats], train["rooms_occupied"])
    pi = permutation_importance(model, test[all_feats], test["rooms_occupied"],
                                scoring="neg_mean_absolute_error", n_repeats=10, random_state=42)
    imp = pd.DataFrame({"feature": all_feats, "mae_increase": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("mae_increase", ascending=False)
    print(imp.round(3).to_string(index=False))

    results.to_csv(LOG_DIR + "/step4_ablation.csv", index=False)
    imp.to_csv(LOG_DIR + "/step4_permutation_importance.csv", index=False)
    print("[DONE - 200] Selection diagnostics saved. Choose SELECTED_FEATURES in config.py.")
    print("=== Step 4 Completed ===")


if __name__ == "__main__":
    run()