-- 今天在DBeaver运行这个文件。连接现有postgre，不需要重新导入数据。
-- 1. 先看十行：解释一行数据代表什么。
SELECT row_id,user_id,merchant_id,coupon_id,discount_raw,distance,
       date_received,date_consumed,redeemed_15d
FROM tianchi_coupon.offline_clean
WHERE has_coupon_receipt ORDER BY row_id LIMIT 10;

-- 2. 先自己重写：总记录、用户、领券记录、15天核销记录分别多少？
SELECT COUNT(*) AS records,
       COUNT(DISTINCT user_id) AS users,
       COUNT(*) FILTER (WHERE has_coupon_receipt) AS coupon_receipts,
       SUM(redeemed_15d) AS redeemed_15d
FROM tianchi_coupon.offline_clean;

-- 3. SELECT DISTINCT 与 GROUP BY 练习：按领取月份统计核销率。
SELECT to_char(date_received,'YYYY-MM') AS receipt_month,
       COUNT(*) AS mature_receipts,
       SUM(redeemed_15d) AS redeemed_15d,
       ROUND(100.0*SUM(redeemed_15d)/NULLIF(COUNT(*),0),2) AS redemption_pct
FROM tianchi_coupon.offline_clean
WHERE label_mature
GROUP BY to_char(date_received,'YYYY-MM') ORDER BY receipt_month;

-- 4. 对照一个真实样本：row_id12442的过去7天有4条领券记录。
-- 文件行序不等于日期先后，因此12443、12444也可能是更早的记录。
WITH current_receipt AS (
    SELECT * FROM tianchi_coupon.offline_clean WHERE row_id=12442
)
SELECT h.row_id,h.date_received,h.coupon_id
FROM current_receipt c
JOIN tianchi_coupon.offline_clean h ON h.user_id=c.user_id
WHERE h.has_coupon_receipt
  AND h.date_received>=c.date_received-7 AND h.date_received<c.date_received
ORDER BY h.date_received,h.row_id;
