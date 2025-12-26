# run_forecast_mysql.py
from dotenv import load_dotenv
load_dotenv()


import os
from datetime import datetime

import pandas as pd
from sqlalchemy import create_engine, text

from model import run_forecast


# ---- ENV VARS (set these in your shell / cron) ----
MYSQL_HOST = os.environ["MYSQL_HOST"]
MYSQL_PORT = os.environ.get("MYSQL_PORT", "3306")
MYSQL_DB = os.environ["MYSQL_DB"]
MYSQL_USER = os.environ["MYSQL_USER"]
MYSQL_PASSWORD = os.environ["MYSQL_PASSWORD"]

INVENTORY_TABLE = os.environ["INVENTORY_TABLE"]
ORDERS_TABLE = os.environ["ORDERS_TABLE"]
CLICK_TABLE = os.environ["CLICK_TABLE"]

OUTPUT_TABLE = os.environ["OUTPUT_TABLE"]


def mysql_engine():
    # Requires: pip install pymysql sqlalchemy
    url = f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
    return create_engine(url)


def ensure_output_table(engine):
    ddl = f"""
    CREATE TABLE IF NOT EXISTS {OUTPUT_TABLE} (
      run_ts DATETIME NOT NULL,
      date DATE NOT NULL,
      product_id VARCHAR(50) NOT NULL,

      current_stock DOUBLE,
      daily_views DOUBLE,
      units_sold DOUBLE,
      demand DOUBLE,

      sarima_forecast DOUBLE,
      prophet_forecast DOUBLE,
      xgb_forecast DOUBLE,
      final_forecast DOUBLE,

      lead_time_days INT,
      review_period_days INT,
      replenishment_qty INT,

      PRIMARY KEY (run_ts, product_id, date),
      INDEX idx_product_date (product_id, date)
    );
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))


def read_inputs(engine):
    inventory = pd.read_sql(f"SELECT * FROM {INVENTORY_TABLE}", engine)
    orders = pd.read_sql(f"SELECT * FROM {ORDERS_TABLE}", engine)
    click = pd.read_sql(f"SELECT * FROM {CLICK_TABLE}", engine)
    return inventory, orders, click


def write_output(engine, out_df: pd.DataFrame, run_ts: datetime):
    out = out_df.copy()
    out["run_ts"] = run_ts.strftime("%Y-%m-%d %H:%M:%S")
    out["date"] = pd.to_datetime(out["date"]).dt.date  # DATE (no time)

    # append results
    out.to_sql(
        OUTPUT_TABLE,
        engine,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=5000,
    )


def main():
    run_ts = datetime.now()
    engine = mysql_engine()

    ensure_output_table(engine)

    inventory, orders, click = read_inputs(engine)

    out_df = run_forecast(inventory, orders, click)

    write_output(engine, out_df, run_ts)

    print(f"[OK] wrote {len(out_df)} rows into `{OUTPUT_TABLE}` with run_ts={run_ts}")


if __name__ == "__main__":
    main()
