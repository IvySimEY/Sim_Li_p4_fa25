#!/bin/bash

# ---- Case 3: Reviews Raw → BigQuery ----
export GOOGLE_APPLICATION_CREDENTIALS="/Users/ivysim/Desktop/Sim_Li_p4_fa25/case3_sentiment_analysis/keys/bq-sa.json"

cd /Users/ivysim/Desktop/Sim_Li_p4_fa25/case3_sentiment_analysis

./.venv/bin/python mysql_to_bq_reviews_raw.py

