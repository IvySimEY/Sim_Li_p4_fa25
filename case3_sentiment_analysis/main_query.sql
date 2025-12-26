BEGIN

-- Step 1: Clean + label
CREATE OR REPLACE TABLE `ecommerce_analytics.reviews_labeled` AS
SELECT
  TO_HEX(MD5(CONCAT(IFNULL(title,''),'||',IFNULL(text,''),'||',CAST(rating AS STRING)))) AS review_key,
  asin,
  rating,
  TIMESTAMP_MILLIS(timestamp) AS review_ts,
  TRIM(CONCAT(IFNULL(title,''),' ',IFNULL(text,''))) AS text_full,
  CASE
    WHEN rating <= 2 THEN 'neg'
    WHEN rating = 3 THEN 'neutral'
    ELSE 'pos'
  END AS label
FROM `ecommerce_analytics.reviews_raw`
WHERE rating IS NOT NULL
  AND LENGTH(TRIM(CONCAT(IFNULL(title,''),' ',IFNULL(text,'')))) > 0;

-- Step 2: Train model (optional to run daily)
CREATE OR REPLACE MODEL `ecommerce_analytics.sentiment_lr`
OPTIONS(
  model_type='logistic_reg',
  input_label_cols=['label'],
  auto_class_weights=TRUE
) AS
SELECT label, text_full
FROM `ecommerce_analytics.reviews_labeled`;

-- Step 3: Score reviews
CREATE OR REPLACE TABLE `ecommerce_analytics.reviews_scored` AS
SELECT
  l.review_key,
  l.asin,
  l.review_ts,
  l.rating,
  p.predicted_label,
  MAX(IF(prob.label='neg',prob.prob,NULL)) AS p_neg,
  MAX(IF(prob.label='neutral',prob.prob,NULL)) AS p_neutral,
  MAX(IF(prob.label='pos',prob.prob,NULL)) AS p_pos
FROM ML.PREDICT(
  MODEL `ecommerce_analytics.sentiment_lr`,
  (SELECT review_key, text_full FROM `ecommerce_analytics.reviews_labeled`)
) p
JOIN `ecommerce_analytics.reviews_labeled` l
ON p.review_key = l.review_key
CROSS JOIN UNNEST(p.predicted_label_probs) AS prob
GROUP BY l.review_key, l.asin, l.review_ts, l.rating, p.predicted_label;

-- Step 4: Aggregate for dashboard
CREATE OR REPLACE TABLE `ecommerce_analytics.product_sentiment_daily` AS
SELECT
  asin,
  DATE(review_ts) AS dt,
  COUNT(*) AS review_count,
  AVG(rating) AS avg_rating,
  AVG(p_neg) AS avg_p_neg,
  AVG(p_pos) AS avg_p_pos
FROM `ecommerce_analytics.reviews_scored`
GROUP BY asin, dt;

END;
