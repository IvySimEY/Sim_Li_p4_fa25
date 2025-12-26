import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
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

MYSQL_TABLE = "reviews_raw"  # your MySQL source table name

def ensure_dataset(client: bigquery.Client, dataset_id: str):
    ds_ref = bigquery.Dataset(dataset_id)
    try:
        client.get_dataset(ds_ref)
    except NotFound:
        client.create_dataset(ds_ref)
        print(f"Created dataset: {dataset_id}")

def load_mysql_to_bq_full_refresh():
    # 1) Connect to MySQL
    engine = create_engine(
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
    )

    # 2) Extract from MySQL (chunked)
    query = f"SELECT * FROM {MYSQL_TABLE}"
    chunks = pd.read_sql(query, con=engine, chunksize=100_000)

    # 3) BigQuery client + ensure dataset exists
    bq_client = bigquery.Client(project=BQ_PROJECT)
    dataset_id = f"{BQ_PROJECT}.{BQ_DATASET}"
    table_id = f"{BQ_PROJECT}.{BQ_DATASET}.{BQ_TABLE}"

    ensure_dataset(bq_client, dataset_id)

    # 4) Load to BigQuery (truncate then append chunks)
    first = True
    total = 0

    for df in chunks:
        # Optional: normalize column names (BigQuery-friendly)
        df.columns = [c.strip().replace(" ", "_") for c in df.columns]

        job_config = bigquery.LoadJobConfig(
            write_disposition=(
                bigquery.WriteDisposition.WRITE_TRUNCATE
                if first else bigquery.WriteDisposition.WRITE_APPEND
            ),
            autodetect=True,
        )

        load_job = bq_client.load_table_from_dataframe(df, table_id, job_config=job_config)
        load_job.result()  # wait
        total += len(df)
        first = False
        print(f"Loaded chunk: {len(df)} rows")

    print(f"Done. Loaded total {total} rows into {table_id}")

if __name__ == "__main__":
    load_mysql_to_bq_full_refresh()
