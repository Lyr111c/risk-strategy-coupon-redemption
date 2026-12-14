-- 全量时点特征v1。使用每日时间轴，RANGE以真实日历天而非最近N条记录计数。
-- UNION包含领券、消费以及成熟标签可见日，避免缺少日期使窗口口径错误。
-- label_ready_date+1为完整15天观察结束后首次可见日期。
-- 数据/口径改变时建立新版本，IF NOT EXISTS不自动更新既有物化视图。
CREATE MATERIALIZED VIEW IF NOT EXISTS tianchi_coupon.entity_daily_v1 AS
WITH entity_events AS (
    SELECT 'user'::text AS entity_type,user_id AS entity_id,date_received AS event_day,
           1::bigint AS claims,0::bigint AS consumptions,0::bigint AS matured,0::bigint AS positives
    FROM tianchi_coupon.offline_clean WHERE has_coupon_receipt
    UNION ALL
    SELECT 'merchant',merchant_id,date_received,1,0,0,0
    FROM tianchi_coupon.offline_clean WHERE has_coupon_receipt
    UNION ALL
    SELECT 'user',user_id,date_consumed,0,1,0,0
    FROM tianchi_coupon.offline_clean WHERE date_consumed IS NOT NULL
    UNION ALL
    SELECT 'merchant',merchant_id,date_consumed,0,1,0,0
    FROM tianchi_coupon.offline_clean WHERE date_consumed IS NOT NULL
    UNION ALL
    SELECT 'user',user_id,label_ready_date+1,0,0,1,redeemed_15d
    FROM tianchi_coupon.offline_clean WHERE label_mature
    UNION ALL
    SELECT 'merchant',merchant_id,label_ready_date+1,0,0,1,redeemed_15d
    FROM tianchi_coupon.offline_clean WHERE label_mature
)
SELECT entity_type,entity_id,event_day,event_day-DATE '2016-01-01' AS day_index,
       SUM(claims)::bigint AS claims,SUM(consumptions)::bigint AS consumptions,
       SUM(matured)::bigint AS matured,SUM(positives)::bigint AS positives
FROM entity_events GROUP BY entity_type,entity_id,event_day;
CREATE UNIQUE INDEX IF NOT EXISTS entity_daily_v1_key ON tianchi_coupon.entity_daily_v1(entity_type,entity_id,event_day);

CREATE MATERIALIZED VIEW IF NOT EXISTS tianchi_coupon.entity_history_v1 AS
SELECT entity_type,entity_id,event_day,
       COALESCE(SUM(claims) OVER w7,0)::bigint AS claim_cnt_7d,
       COALESCE(SUM(claims) OVER w30,0)::bigint AS claim_cnt_30d,
       COALESCE(SUM(consumptions) OVER w30,0)::bigint AS consumption_cnt_30d,
       SUM(matured) OVER wm AS mature_history_receipts,
       SUM(positives) OVER wm/NULLIF(SUM(matured) OVER wm,0) AS mature_history_redemption_rate
FROM tianchi_coupon.entity_daily_v1
WINDOW w7 AS (PARTITION BY entity_type,entity_id ORDER BY day_index RANGE BETWEEN 7 PRECEDING AND 1 PRECEDING),
       w30 AS (PARTITION BY entity_type,entity_id ORDER BY day_index RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING),
       wm AS (PARTITION BY entity_type,entity_id ORDER BY day_index RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW);
CREATE UNIQUE INDEX IF NOT EXISTS entity_history_v1_key ON tianchi_coupon.entity_history_v1(entity_type,entity_id,event_day);

CREATE MATERIALIZED VIEW IF NOT EXISTS tianchi_coupon.features_full_v1 AS
SELECT c.row_id,c.user_id,c.merchant_id,c.date_received,
       c.distance,(c.distance IS NULL)::integer AS distance_missing,
       (c.discount_type='threshold')::integer AS discount_is_threshold,
       c.min_spend,c.reduction,c.pay_ratio,EXTRACT(ISODOW FROM c.date_received)::integer AS receipt_weekday,
       u.claim_cnt_7d AS user_claim_cnt_7d,u.claim_cnt_30d AS user_claim_cnt_30d,
       u.consumption_cnt_30d AS user_consumption_cnt_30d,
       u.mature_history_receipts AS user_mature_history_receipts,
       u.mature_history_redemption_rate AS user_mature_history_redemption_rate,
       (u.mature_history_receipts=0)::integer AS user_no_mature_history,
       m.claim_cnt_7d AS merchant_claim_cnt_7d,m.claim_cnt_30d AS merchant_claim_cnt_30d,
       m.consumption_cnt_30d AS merchant_consumption_cnt_30d,
       m.mature_history_receipts AS merchant_mature_history_receipts,
       m.mature_history_redemption_rate AS merchant_mature_history_redemption_rate,
       (m.mature_history_receipts=0)::integer AS merchant_no_mature_history
FROM tianchi_coupon.offline_clean c
JOIN tianchi_coupon.entity_history_v1 u ON u.entity_type='user' AND u.entity_id=c.user_id AND u.event_day=c.date_received
JOIN tianchi_coupon.entity_history_v1 m ON m.entity_type='merchant' AND m.entity_id=c.merchant_id AND m.event_day=c.date_received
WHERE c.has_coupon_receipt;
CREATE UNIQUE INDEX IF NOT EXISTS features_full_v1_row_id ON tianchi_coupon.features_full_v1(row_id);
ANALYZE tianchi_coupon.features_full_v1;

SELECT COUNT(*) AS feature_rows,COUNT(DISTINCT row_id) AS unique_rows,
       COUNT(*) FILTER(WHERE user_claim_cnt_7d>user_claim_cnt_30d) AS invalid_window_counts
FROM tianchi_coupon.features_full_v1;
