# model.py
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ========= Config =========
TOP_N_PRODUCTS = 50          # increase if you want more SKUs in the app
FORECAST_HORIZON = 30        # days
MIN_HISTORY_DAYS = 90        # skip very short series
RANDOM_SEED = 42


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return mae, rmse


def make_features(sdf: pd.DataFrame) -> pd.DataFrame:
    """Create lag/rolling features per SKU."""
    sdf = sdf.sort_index()

    # demand is the target
    y = sdf["demand"].astype(float)

    sdf["lag_1"] = y.shift(1)
    sdf["lag_2"] = y.shift(2)
    sdf["lag_7"] = y.shift(7)
    sdf["roll_7"] = y.shift(1).rolling(7).mean()
    sdf["roll_30"] = y.shift(1).rolling(30).mean()

    # optional calendar features (cheap, useful)
    sdf["dow"] = sdf.index.dayofweek
    sdf["month"] = sdf.index.month

    return sdf


def fit_sarima(train_y: pd.Series, steps: int) -> np.ndarray:
    """Fast-ish SARIMA. (Weekly seasonality)"""
    model = SARIMAX(
        train_y,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False)
    fcst = res.forecast(steps=steps)
    return fcst.to_numpy()


def fit_prophet(train_df: pd.DataFrame, steps: int) -> np.ndarray:
    """Prophet forecast for daily series."""
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
    )
    m.fit(train_df)

    future = m.make_future_dataframe(periods=steps, freq="D")
    pred = m.predict(future)["yhat"].tail(steps).to_numpy()
    return pred


def run_forecast(inventory: pd.DataFrame, orders: pd.DataFrame, click: pd.DataFrame) -> pd.DataFrame:
    """
    Input:
      inventory: columns [date, product_id, current_stock] (or qty -> renamed)
      orders:    columns [date, product_id, units_sold]
      click:     columns [date, product_id, daily_views] (or similar)
    Output:
      out_df: forecast table with replenishment_qty
    """
    np.random.seed(RANDOM_SEED)

    # ---- basic types ----
    for df in (inventory, orders, click):
        if "date" not in df.columns:
            raise ValueError("Each input table must have a 'date' column.")
        df["date"] = pd.to_datetime(df["date"])

    if "product_id" not in inventory.columns or "product_id" not in orders.columns or "product_id" not in click.columns:
        raise ValueError("Each input table must have a 'product_id' column.")

    # unify inventory stock column
    if "qty" in inventory.columns and "current_stock" not in inventory.columns:
        inventory = inventory.rename(columns={"qty": "current_stock"})
    if "current_stock" not in inventory.columns:
        # allow pipeline to run even if missing stock
        inventory = inventory.copy()
        inventory["current_stock"] = 0

    # ---- merge datasets ----
    df = inventory.merge(orders, on=["product_id", "date"], how="left")
    df = df.merge(click, on=["product_id", "date"], how="left")

    # ensure units_sold exists
    if "units_sold" not in df.columns:
        df["units_sold"] = 0
    df["units_sold"] = df["units_sold"].fillna(0)

    # ensure daily_views exists
    if "daily_views" not in df.columns:
        for cand in ["views", "page_views", "product_views"]:
            if cand in df.columns:
                df["daily_views"] = df[cand]
                break
        else:
            df["daily_views"] = 0
    df["daily_views"] = df["daily_views"].fillna(0)

    # Demand = units_sold
    df["demand"] = df["units_sold"].astype(float)

    # pick top products by total demand
    totals = df.groupby("product_id")["demand"].sum().sort_values(ascending=False)
    product_ids = totals.head(TOP_N_PRODUCTS).index.tolist()

    all_out = []
    metrics = []

    for pid in product_ids:
        sdf = df[df["product_id"] == pid].copy().sort_values("date")

        # daily frequency index
        sdf = sdf.set_index("date").asfreq("D")

        # stock ffill/bfill
        sdf["current_stock"] = sdf["current_stock"].ffill().bfill().fillna(0)

        # activity defaults
        sdf["daily_views"] = sdf["daily_views"].fillna(0)
        sdf["units_sold"] = sdf["units_sold"].fillna(0)
        sdf["demand"] = sdf["demand"].fillna(0)

        # need enough history
        if len(sdf) < (MIN_HISTORY_DAYS + FORECAST_HORIZON):
            continue

        sdf = make_features(sdf).dropna()

        if len(sdf) < (MIN_HISTORY_DAYS + FORECAST_HORIZON):
            continue

        train = sdf.iloc[:-FORECAST_HORIZON]
        test = sdf.iloc[-FORECAST_HORIZON:]

        y_train = train["demand"]
        y_test = test["demand"].to_numpy()

        # --- SARIMA ---
        try:
            sarima_pred = fit_sarima(y_train, steps=len(test))
        except Exception:
            sarima_pred = np.full(len(test), y_train.tail(7).mean())

        # --- Prophet ---
        try:
            # IMPORTANT: y_train.reset_index() yields columns ['date','demand']
            prophet_train = y_train.reset_index().rename(columns={"date": "ds", "demand": "y"})
            prophet_pred = fit_prophet(prophet_train, steps=len(test))
        except Exception:
            prophet_pred = np.full(len(test), y_train.tail(7).mean())

        # --- XGBoost ---
        feature_cols = ["lag_1", "lag_2", "lag_7", "roll_7", "roll_30", "dow", "month", "daily_views"]
        X_train = train[feature_cols]
        X_test = test[feature_cols]

        xgb = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_SEED,
        )
        xgb.fit(X_train, y_train)
        xgb_pred = xgb.predict(X_test)

        # clip non-negative
        sarima_pred = np.clip(sarima_pred, 0, None)
        prophet_pred = np.clip(prophet_pred, 0, None)
        xgb_pred = np.clip(xgb_pred, 0, None)

        # metrics
        mae_s, rmse_s = evaluate_model(y_test, sarima_pred)
        mae_p, rmse_p = evaluate_model(y_test, prophet_pred)
        mae_x, rmse_x = evaluate_model(y_test, xgb_pred)
        metrics.append([pid, y_train.mean(), mae_s, rmse_s, mae_p, rmse_p, mae_x, rmse_x])

        out = test[["current_stock", "daily_views", "units_sold", "demand"]].copy()
        out["product_id"] = pid
        out["sarima_forecast"] = sarima_pred
        out["prophet_forecast"] = prophet_pred
        out["xgb_forecast"] = xgb_pred

        out = out.reset_index().rename(columns={"date": "date"})
        all_out.append(out)

    if not all_out:
        raise RuntimeError("No products produced forecasts. Check date coverage and column names.")

    out_df = pd.concat(all_out, ignore_index=True)

    # final_forecast = blend Prophet + XGBoost
    out_df["final_forecast"] = 0.5 * out_df["prophet_forecast"] + 0.5 * out_df["xgb_forecast"]

    # ---- Replenishment policy (ROP-like order-up-to) ----
    out_df["date"] = pd.to_datetime(out_df["date"])
    out_df = out_df.sort_values(["product_id", "date"]).reset_index(drop=True)

    rng = np.random.default_rng(42)
    pids = out_df["product_id"].unique()

    lead_time_days = rng.integers(7, 15, size=len(pids))
    review_period_days = rng.integers(5, 10, size=len(pids))

    params = pd.DataFrame({
        "product_id": pids,
        "lead_time_days": lead_time_days,
        "review_period_days": review_period_days,
    })
    out_df = out_df.merge(params, on="product_id", how="left")

    def _roll_mean(s): return s.rolling(30, min_periods=7).mean()
    def _roll_std(s): return s.rolling(30, min_periods=7).std()

    out_df["mu_demand"] = out_df.groupby("product_id")["demand"].transform(_roll_mean)
    out_df["sigma_demand"] = out_df.groupby("product_id")["demand"].transform(_roll_std).fillna(0.0)
    out_df["mu_demand"] = out_df["mu_demand"].fillna(out_df.groupby("product_id")["demand"].transform("mean"))

    z = 1.65  # ~95% service level
    lt = out_df["lead_time_days"].astype(float)
    rp = out_df["review_period_days"].astype(float)

    safety = z * out_df["sigma_demand"] * np.sqrt(lt)
    order_up_to = out_df["mu_demand"] * (lt + rp) + safety

    out_df["replenishment_qty"] = (order_up_to - out_df["current_stock"]).clip(lower=0).round(0).astype(int)

    # cleanup helper cols
    out_df.drop(columns=["mu_demand", "sigma_demand"], inplace=True, errors="ignore")

    return out_df


if __name__ == "__main__":
    INVENTORY_PATH = "inventory_daily.csv"
    ORDERS_PATH = "daily_orders.csv"
    CLICK_PATH = "clickstream_features.csv"
    OUT_PATH = "forecast_output.csv"

    print("Loading CSVs...")
    inventory = pd.read_csv(INVENTORY_PATH)
    orders = pd.read_csv(ORDERS_PATH)
    click = pd.read_csv(CLICK_PATH)

    out_df = run_forecast(inventory, orders, click)
    out_df.to_csv(OUT_PATH, index=False)
    print(f"Saved: {OUT_PATH} (rows={len(out_df)}, skus={out_df['product_id'].nunique()})")
