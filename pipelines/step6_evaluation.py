import os
import pandas as pd
import matplotlib.pyplot as plt
from helpers import MODEL_COLS, score_table, block_bootstrap_mae_diff
from config import CACHE_DIR, LOG_DIR, FIG_DIR, CAPACITY_PROXY


def run():
    print("=== Step 6: Evaluation ===")
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    preds = pd.read_csv(CACHE_DIR + "/backtest_predictions.csv", parse_dates=["stay_date"])
    n0 = len(preds)
    preds = preds.dropna(subset=list(MODEL_COLS.values())).reset_index(drop=True)
    print(f"[INFO] rows scored: {len(preds)} of {n0} (all models on identical rows)")

    cap = preds["hotel"].map(CAPACITY_PROXY)
    preds["near_cap"] = preds["rooms_occupied"] >= 0.95 * cap

    cols = ["mae", "rmse", "mape", "wape", "bias"]

    # Step 6.1: Overall and by lead
    overall = score_table(preds.assign(all="all"), "all").drop(columns="all")
    print("[RESULT] overall\n", overall.set_index("model")[["n"] + cols].round(2))
    by_lead = score_table(preds, "lead")
    print("[RESULT] by lead\n", by_lead.pivot(index="model", columns="lead", values=["mae", "wape", "bias"]).round(2))

    # Step 6.2: By hotel and lead
    by_hl = score_table(preds, ["hotel", "lead"])
    print("[RESULT] MAE by hotel and lead\n", by_hl.pivot(index="model", columns=["hotel", "lead"], values="mae").round(2))

    # Step 6.3: By fold (month) and by capacity regime
    by_fold = score_table(preds, "fold")
    print("[RESULT] MAE by fold\n", by_fold.pivot(index="model", columns="fold", values="mae").round(1))
    by_cap = score_table(preds, "near_cap")
    print("[RESULT] MAE by near-capacity flag\n", by_cap.pivot(index="model", columns="near_cap", values="mae").round(2))

    # Step 6.4: Paired block bootstrap, negative means the first model is better
    pairs = [("pred_pickup", "pred_ratio"), ("pred_pickup", "same_dow_mean4"),
             ("pred_pickup", "stly"), ("pred_direct", "pred_pickup")]
    rows = []
    for lead, g in preds.groupby("lead"):
        for a, b in pairs:
            m, lo, hi = block_bootstrap_mae_diff(g, a, b)
            rows.append({"lead": lead, "a": a, "b": b, "mae_diff": m, "ci_low": lo, "ci_high": hi})
    boot = pd.DataFrame(rows)
    print("[RESULT] MAE difference, a minus b, 95% block-bootstrap CI\n", boot.round(2).to_string(index=False))

    for name, tbl in [("overall", overall), ("by_lead", by_lead), ("by_hotel_lead", by_hl),
                      ("by_fold", by_fold), ("by_near_cap", by_cap), ("bootstrap", boot)]:
        tbl.to_csv(f"{LOG_DIR}/step6_{name}.csv", index=False)

    # Step 6.5: Actual vs predicted, 30-day lead
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for ax, (h, g) in zip(axes, preds[preds["lead"] == 30].groupby("hotel")):
        g = g.sort_values("stay_date")
        ax.plot(g["stay_date"], g["rooms_occupied"], color="black", lw=1.2, label="actual")
        for label, col in [("pickup", "pred_pickup"), ("pickup_ratio", "pred_ratio"), ("same_dow_mean4", "same_dow_mean4")]:
            ax.plot(g["stay_date"], g[col], lw=0.8, label=label)
        ax.set_title(f"{h}, 30-day lead")
        ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(FIG_DIR + "/backtest_lead30.png", dpi=150, bbox_inches="tight")

    print(f"[DONE - 200] Tables saved to {LOG_DIR}, figure saved to {FIG_DIR}")
    print("=== Step 6 Completed ===")


if __name__ == "__main__":
    run()