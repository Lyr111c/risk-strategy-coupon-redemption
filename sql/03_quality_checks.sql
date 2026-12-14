SELECT COUNT(*) AS raw_rows FROM tianchi_coupon.offline_raw;
SELECT COUNT(*) AS clean_rows,
       COUNT(DISTINCT user_id) AS users,
       COUNT(DISTINCT merchant_id) AS merchants,
       COUNT(*) FILTER (WHERE is_exact_duplicate) AS extra_duplicates,
       COUNT(*) FILTER (WHERE distance IS NULL) AS missing_distance,
       COUNT(*) FILTER (WHERE date_consumed < date_received) AS consumption_before_receipt,
       COUNT(*) FILTER (WHERE (coupon_id IS NOT NULL) <> (date_received IS NOT NULL)) AS receipt_mismatch,
       MIN(date_received) AS first_receipt, MAX(date_received) AS last_receipt,
       MIN(date_consumed) AS first_consumption, MAX(date_consumed) AS last_consumption
FROM tianchi_coupon.offline_clean;
