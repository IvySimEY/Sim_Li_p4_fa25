import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from google.cloud import bigquery
from google.api_core.exceptions import NotFound

load_dotenv()

MYSQL_HOST = os.environ["MYSQL_HOST"]
MYSQL_PORT = os.environ.get("MYSQL_PORT", "3306")
MYSQL_DB = os.environ["MYSQL_DB"]
MYSQL_USER = os.environ["MYSQL_USER"]
MYSQL_PASSWORD = os.environ["MYSQL_PASSWORD"]

BQ_PROJECT = os.environ["BQ_PROJECT"]
BQ_DATASET = os.environ["BQ_DATASET"]
BQ_TABLE = os.environ["BQ_TABLE"]

SALES_DATA_QUERY = """
WITH latest_ship AS (
  SELECT
    osi.*,
    ROW_NUMBER() OVER (
      PARTITION BY osi.order_id
      ORDER BY osi.estimated_delivery_date DESC, osi.tracking_id DESC
    ) AS rn
  FROM order_shipping_info osi
)
SELECT
  DATE(o.order_date) AS Date,
  p.product_category_name AS Product,
  COALESCE(c.cour_state, c.cour_country, 'Unknown') AS Region,
  SUM(oi.qty) AS Units_Sold,
  SUM(oi.qty * oi.price_at_purchase) AS Revenue,
  ROUND(AVG(r.rating), 2) AS Customer_Satisfaction
FROM orders o
JOIN order_items oi
  ON oi.order_id = o.order_id
JOIN products p
  ON p.product_id = oi.product_id
LEFT JOIN review r
  ON r.order_id = oi.order_id
 AND r.order_line_no = oi.order_line_no
 AND r.product_id = oi.product_id
LEFT JOIN latest_ship ls
  ON ls.order_id = o.order_id
 AND ls.rn = 1
LEFT JOIN courier c
  ON c.CourierID = ls.CourierID
GROUP BY
  DATE(o.order_date),
  p.product_category_name,
  Region
ORDER BY
  Date, Product, Region;

"""


def mysql_engine():
    uri = (
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
    )
    return create_engine(uri)

def extract_sales_dataset(engine) -> pd.DataFrame:
    return pd.read_sql(text(SALES_DATA_QUERY), engine)

def drop_bq_table_if_exists(client: bigquery.Client, table_id: str):
    try:
        client.get_table(table_id)
        client.delete_table(table_id)
        print(f"Dropped existing BigQuery table: {table_id}")
    except NotFound:
        print(f"No existing BigQuery table to drop: {table_id}")

def load_to_bigquery(df: pd.DataFrame):
    client = bigquery.Client(project=BQ_PROJECT)
    table_id = f"{BQ_PROJECT}.{BQ_DATASET}.{BQ_TABLE}"

    drop_bq_table_if_exists(client, table_id)

    # (Optional but helpful) ensure types are clean before load
    # BigQuery will infer, but this reduces surprises.
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"]).dt.date
        df["Units_Sold"] = df["Units_Sold"].astype("Int64")
        df["Revenue"] = df["Revenue"].astype(float)
        df["Customer_Satisfaction"] = df["Customer_Satisfaction"].astype(float)

    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_EMPTY
    )

    job = client.load_table_from_dataframe(df, table_id, job_config=job_config)
    job.result()

    tbl = client.get_table(table_id)
    print(f"Loaded {tbl.num_rows} rows into {table_id}")

def main():
    eng = mysql_engine()
    df = extract_sales_dataset(eng)

    print(f"Extracted {len(df)} rows from MySQL join dataset ({MYSQL_DB})")

    if df.empty:
        print("MySQL returned 0 rows. (BigQuery table will still be dropped if it existed.)")

    load_to_bigquery(df)

if __name__ == "__main__":
    main()