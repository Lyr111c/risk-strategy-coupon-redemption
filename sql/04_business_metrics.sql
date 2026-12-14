-- 一行样本为原始领券记录；不是唯一订单或去重用户。
SELECT COUNT(*) AS mature_receipts,
       SUM(redeemed_15d) AS redeemed_15d,
       AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.offline_clean WHERE label_mature;

SELECT to_char(date_received,'YYYY-MM') AS receipt_month,
       COUNT(*) AS receipts,
       SUM(redeemed_15d) AS redeemed_15d,
       COUNT(DISTINCT user_id) AS users,
       AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.offline_clean WHERE label_mature
GROUP BY to_char(date_received,'YYYY-MM') ORDER BY receipt_month;

WITH segmented AS (
    SELECT *, CASE WHEN distance IS NULL THEN 'missing' WHEN distance=0 THEN '0'
                  WHEN distance BETWEEN 1 AND 2 THEN '1-2'
                  WHEN distance BETWEEN 3 AND 5 THEN '3-5'
                  WHEN distance BETWEEN 6 AND 10 THEN '6-10' ELSE '>10' END AS distance_band
    FROM tianchi_coupon.offline_clean WHERE label_mature
)
SELECT distance_band,COUNT(*) AS receipts,SUM(redeemed_15d) AS redeemed_15d,
       AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM segmented GROUP BY distance_band ORDER BY distance_band;

SELECT discount_type,COUNT(*) AS receipts,SUM(redeemed_15d) AS redeemed_15d,
       AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.offline_clean WHERE label_mature GROUP BY discount_type;

SELECT 'retain_all' AS policy,COUNT(*) AS receipts,SUM(redeemed_15d) AS redeemed_15d,
       AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.offline_clean WHERE label_mature
UNION ALL
SELECT 'exact_duplicates_removed',COUNT(*),SUM(redeemed_15d),AVG(redeemed_15d::numeric)
FROM tianchi_coupon.offline_clean WHERE label_mature AND NOT is_exact_duplicate;
