-- 全量清洗物化视图：先导入原始表再执行。
-- 源数据必须先通过 Python 质量检查，to_date不能替代严格原始日期校验。
-- 保留完全重复行，仅标记第2次及之后出现。
CREATE MATERIALIZED VIEW IF NOT EXISTS tianchi_coupon.offline_clean AS
WITH parsed AS (
    SELECT row_id,
           user_id_text::bigint AS user_id,
           merchant_id_text::bigint AS merchant_id,
           NULLIF(coupon_id_text,'null')::bigint AS coupon_id,
           NULLIF(discount_rate_text,'null') AS discount_raw,
           NULLIF(distance_text,'null')::integer AS distance,
           to_date(NULLIF(date_received_text,'null'),'YYYYMMDD') AS date_received,
           to_date(NULLIF(date_consumed_text,'null'),'YYYYMMDD') AS date_consumed,
           ROW_NUMBER() OVER (
               PARTITION BY user_id_text,merchant_id_text,coupon_id_text,
                            discount_rate_text,distance_text,date_received_text,date_consumed_text
               ORDER BY row_id
           ) > 1 AS is_exact_duplicate
    FROM tianchi_coupon.offline_raw
), discount AS (
    SELECT *,
           CASE WHEN discount_raw LIKE '%:%' THEN 'threshold'
                WHEN discount_raw IS NOT NULL THEN 'direct' ELSE 'missing' END AS discount_type,
           CASE WHEN discount_raw LIKE '%:%' THEN split_part(discount_raw,':',1)::numeric END AS min_spend,
           CASE WHEN discount_raw LIKE '%:%' THEN split_part(discount_raw,':',2)::numeric END AS reduction,
           CASE WHEN discount_raw LIKE '%:%'
                THEN 1-split_part(discount_raw,':',2)::numeric/NULLIF(split_part(discount_raw,':',1)::numeric,0)
                ELSE discount_raw::numeric END AS pay_ratio,
           coupon_id IS NOT NULL AND date_received IS NOT NULL AS has_coupon_receipt,
           date_consumed-date_received AS days_to_consume,
           date_received+15 AS label_ready_date
    FROM parsed
)
SELECT *,
       has_coupon_receipt AND label_ready_date <= DATE '2016-06-30' AS label_mature,
       CASE WHEN has_coupon_receipt AND label_ready_date <= DATE '2016-06-30'
            THEN CASE WHEN days_to_consume BETWEEN 0 AND 15 THEN 1 ELSE 0 END END AS redeemed_15d,
       CASE WHEN has_coupon_receipt AND date_consumed IS NOT NULL THEN 'coupon_consumed'
            WHEN has_coupon_receipt THEN 'coupon_not_observed_consumed'
            WHEN coupon_id IS NULL AND date_consumed IS NOT NULL THEN 'no_coupon_consumption'
            ELSE 'other' END AS record_type
FROM discount;
CREATE UNIQUE INDEX IF NOT EXISTS offline_clean_row_id ON tianchi_coupon.offline_clean(row_id);
CREATE INDEX IF NOT EXISTS offline_clean_user_receipt ON tianchi_coupon.offline_clean(user_id,date_received) WHERE has_coupon_receipt;
CREATE INDEX IF NOT EXISTS offline_clean_user_consume ON tianchi_coupon.offline_clean(user_id,date_consumed) WHERE date_consumed IS NOT NULL;
CREATE INDEX IF NOT EXISTS offline_clean_receipt ON tianchi_coupon.offline_clean(date_received);
ANALYZE tianchi_coupon.offline_clean;
-- pay_ratio对满减券仅表示刚好达到门槛时的实付比例，没有本单真实金额。
