"""Run the sales & demand forecasting pipeline."""
import importlib.util
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from retail_intel.evaluation.forecast import evaluate_forecast
from retail_intel.features.time_series import aggregate_daily, make_folds
from retail_intel.models.lgbm_forecast import LightGBMForecaster
from retail_intel.models.naive import NaiveForecaster
from retail_intel.models.prophet_forecast import ProphetForecaster
from retail_intel.models.sarima import SARIMAForecaster

ROOT = Path(__file__).resolve().parents[3]
TRANSACTIONS = ROOT / "data" / "processed" / "transactions.parquet"
CONFIG = ROOT / "configs" / "forecast.yaml"
MODELS_DIR = ROOT / "artifacts" / "models"
REPORTS_DIR = ROOT / "artifacts" / "reports"


def load_config() -> dict:
    with CONFIG.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _make_model(name: str, cfg: dict):
    if name == "naive":
        return NaiveForecaster(window=cfg["naive"]["window"])
    if name == "sarima":
        return SARIMAForecaster(
            order=tuple(cfg["sarima"]["order"]),
            seasonal_order=tuple(cfg["sarima"]["seasonal_order"]),
        )
    if name == "lightgbm":
        lgbm = cfg["lightgbm"]
        return LightGBMForecaster(
            n_estimators=lgbm["n_estimators"],
            learning_rate=lgbm["learning_rate"],
            max_depth=lgbm["max_depth"],
            num_leaves=lgbm["num_leaves"],
            min_child_samples=lgbm["min_child_samples"],
            lags=lgbm["lags"],
            rolling_windows=lgbm["rolling_windows"],
            seed=cfg["seed"],
        )
    if name == "prophet":
        return ProphetForecaster()
    raise ValueError(f"unknown model: {name}")


def _available_models(cfg: dict) -> list[str]:
    models = ["naive", "sarima", "lightgbm"]
    if (
        cfg.get("prophet", {}).get("enabled", False)
        and importlib.util.find_spec("prophet") is not None
    ):
        models.append("prophet")
    return models


def _run_fold(daily, target, fold, model_name, cfg):
    train_end, test_start, test_end = fold
    train = daily[daily["date"] <= train_end].copy()
    test = daily[(daily["date"] >= test_start) & (daily["date"] <= test_end)].copy()
    if len(test) == 0:
        return None
    try:
        model = _make_model(model_name, cfg)
        model.fit(train, target)
        pred = model.predict(train, target, horizon=len(test))
        y_true = test[target].values.astype(float)
        y_pred = pred[target].values.astype(float)[: len(y_true)]
        metrics = evaluate_forecast(y_true, y_pred)
        return {
            "metrics": metrics,
            "y_true": y_true,
            "y_pred": y_pred,
            "dates": test["date"].values,
        }
    except Exception as exc:
        return {"error": str(exc)}


def _evaluate_target(daily, target, folds, model_names, cfg):
    rows = []
    fold_preds = {name: [] for name in model_names}
    for model_name in model_names:
        per_fold_metrics = []
        for fold in folds:
            res = _run_fold(daily, target, fold, model_name, cfg)
            if res is None or "error" in res:
                continue
            per_fold_metrics.append(res["metrics"])
            fold_preds[model_name].append(
                {
                    "dates": res["dates"],
                    "y_true": res["y_true"],
                    "y_pred": res["y_pred"],
                }
            )
        if not per_fold_metrics:
            continue
        rows.append(
            {
                "model": model_name,
                "mae": float(np.mean([m["mae"] for m in per_fold_metrics])),
                "rmse": float(np.mean([m["rmse"] for m in per_fold_metrics])),
                "smape": float(np.mean([m["smape"] for m in per_fold_metrics])),
                "n_folds": len(per_fold_metrics),
            }
        )
    comparison = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    return comparison, fold_preds


def _plot_folds(daily, target, fold_preds, best_name, path):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(
        daily["date"], daily[target], color="lightgray", linewidth=1, label="actual (full)"
    )
    for i, fp in enumerate(fold_preds.get(best_name, [])):
        ax.plot(
            pd.to_datetime(fp["dates"]),
            fp["y_pred"],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=f"{best_name} fold {i+1}",
        )
        ax.scatter(
            pd.to_datetime(fp["dates"]),
            fp["y_true"],
            color="black",
            s=6,
            alpha=0.4,
            zorder=3,
        )
    ax.set_xlabel("date")
    ax.set_ylabel(target)
    ax.set_title(f"{target}: backtest predictions vs actual")
    ax.legend(fontsize=8, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_comparison(comparisons: dict, path):
    fig, axes = plt.subplots(1, len(comparisons), figsize=(11, 4), sharey=False)
    if len(comparisons) == 1:
        axes = [axes]
    for ax, (target, comp) in zip(axes, comparisons.items(), strict=False):
        ax.bar(comp["model"], comp["mae"], color="C0")
        ax.set_title(f"{target} (MAE, lower is better)")
        ax.set_ylabel("MAE")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_future(daily, target, future_df, path):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(daily["date"], daily[target], color="C0", linewidth=1, label="history")
    ax.plot(
        future_df["date"],
        future_df[target],
        color="C3",
        linewidth=2,
        label="forecast",
    )
    ax.set_xlabel("date")
    ax.set_ylabel(target)
    ax.set_title(f"{target}: 30-day forecast")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    horizon = cfg["horizon"]
    n_folds = cfg["n_folds"]
    min_train_days = cfg["min_train_days"]
    targets = cfg["targets"]
    np.random.seed(seed)

    print("[1/7] Loading transactions...")
    df = pd.read_parquet(TRANSACTIONS)
    print(f"      {len(df):,} rows")

    print("[2/7] Aggregating to daily...")
    daily = aggregate_daily(df)
    print(f"      {len(daily):,} days | {daily['date'].min().date()} -> {daily['date'].max().date()}")
    print(
        f"      avg daily revenue={daily['daily_revenue'].mean():,.2f} | "
        f"avg daily orders={daily['daily_orders'].mean():,.1f}"
    )

    print("[3/7] Creating rolling-origin folds...")
    folds = make_folds(
        daily["date"], horizon=horizon, n_folds=n_folds, min_train_days=min_train_days
    )
    print(f"      {len(folds)} folds:")
    for i, (tr_end, te_start, te_end) in enumerate(folds, start=1):
        print(
            f"        fold {i}: train until {pd.Timestamp(tr_end).date()}, "
            f"test {pd.Timestamp(te_start).date()} -> {pd.Timestamp(te_end).date()}"
        )

    model_names = _available_models(cfg)
    print(f"[4/7] Models: {model_names}")

    comparisons = {}
    all_preds = {}
    best_models = {}
    for target in targets:
        print(f"[5/7] Backtesting {target}...")
        comp, fold_preds = _evaluate_target(daily, target, folds, model_names, cfg)
        comparisons[target] = comp
        all_preds[target] = fold_preds
        if comp.empty:
            print(f"      all models failed for {target}; skipping")
            continue
        best_name = str(comp.iloc[0]["model"])
        best_models[target] = best_name
        print(comp.to_string(index=False))
        print(f"      -> best: {best_name}")

    print("[6/7] Refitting best model on full data and forecasting future...")
    future_dfs = {}
    for target in targets:
        if target not in best_models:
            continue
        best_name = best_models[target]
        model = _make_model(best_name, cfg)
        model.fit(daily, target)
        future = model.predict(daily, target, horizon=horizon)
        future_dfs[target] = future
        print(f"      {target}: refit {best_name}, forecast {horizon} days")

    print("[7/7] Saving artifacts...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    for target in targets:
        if target in best_models and target in future_dfs:
            best_name = best_models[target]
            model = _make_model(best_name, cfg)
            model.fit(daily, target)
            joblib.dump(
                {"model": model, "name": best_name, "target": target},
                MODELS_DIR / f"forecast_{target}.joblib",
            )

    manifest = {
        "phase": "forecast",
        "seed": seed,
        "horizon": horizon,
        "n_folds": n_folds,
        "targets": targets,
        "models_evaluated": model_names,
        "best_models": best_models,
        "comparisons": {t: comparisons[t].to_dict(orient="records") for t in targets},
        "n_days": len(daily),
        "date_range": {
            "start": str(daily["date"].min().date()),
            "end": str(daily["date"].max().date()),
        },
        "config": cfg,
    }
    (MODELS_DIR / "forecast_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    all_comp = pd.concat(
        [comparisons[t].assign(target=t) for t in targets if not comparisons[t].empty],
        ignore_index=True,
    )
    all_comp.to_csv(REPORTS_DIR / "forecast_comparison.csv", index=False)

    for target in targets:
        if target in future_dfs:
            future_dfs[target].to_csv(
                REPORTS_DIR / f"forecast_future_{target}.csv", index=False
            )
        if target in all_preds and target in best_models:
            _plot_folds(
                daily,
                target,
                all_preds[target],
                best_models[target],
                REPORTS_DIR / f"forecast_{target}.png",
            )
        if target in future_dfs:
            _plot_future(
                daily, target, future_dfs[target], REPORTS_DIR / f"forecast_future_{target}.png"
            )

    _plot_comparison(comparisons, REPORTS_DIR / "forecast_comparison.png")

    print("\nDone.")
    print(f"  manifest: {MODELS_DIR}/forecast_manifest.json")
    print(f"  models:   {MODELS_DIR}/forecast_*.joblib")
    print(f"  plots:    {REPORTS_DIR}/forecast_*.png")


if __name__ == "__main__":
    main()
