#!/bin/bash

# ---- Case 2: MySQL → BigQuery ----
export GOOGLE_APPLICATION_CREDENTIALS="/Users/ivysim/Desktop/Sim_Li_p4_fa25/case2_mysql_to_bigquery/keys/bq-sa.json"

cd /Users/ivysim/Desktop/Sim_Li_p4_fa25/case2_mysql_to_bigquery/

./.venv/bin/python mysql_to_bigquery.py

