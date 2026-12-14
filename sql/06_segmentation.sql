-- 第二阶段：仅2–3月开发集。1月用户画像固定在2月1日开始时。
-- 全部为描述性分析视图，不是逐单动态特征或上线策略。
CREATE OR REPLACE VIEW tianchi_coupon.dev_claims AS
SELECT *,to_char(date_received,'YYYY-MM') AS receipt_month,
       CASE WHEN distance IS NULL THEN 'missing' WHEN distance=0 THEN '0'
            WHEN distance BETWEEN 1 AND 2 THEN '1-2'
            WHEN distance BETWEEN 3 AND 5 THEN '3-5' ELSE '6-10' END AS distance_band
FROM tianchi_coupon.offline_clean
WHERE label_mature AND date_received>=DATE '2016-02-01'
  AND date_received<DATE '2016-04-01';

CREATE OR REPLACE VIEW tianchi_coupon.january_user_profile AS
SELECT user_id,COUNT(*) AS january_claims,
       COUNT(*) FILTER (WHERE label_ready_date<DATE '2016-02-01') AS january_mature_claims,
       COALESCE(SUM(redeemed_15d) FILTER (WHERE label_ready_date<DATE '2016-02-01'),0) AS january_mature_redemptions
FROM tianchi_coupon.offline_clean
WHERE has_coupon_receipt AND date_received<DATE '2016-02-01'
GROUP BY user_id;

CREATE OR REPLACE VIEW tianchi_coupon.dev_user_segments AS
SELECT c.*,
       COALESCE(p.january_claims,0) AS january_claims,
       CASE WHEN p.user_id IS NULL THEN '0' WHEN p.january_claims=1 THEN '1'
            WHEN p.january_claims<=3 THEN '2-3' ELSE '4+' END AS prior_claim_band,
       CASE WHEN COALESCE(p.january_mature_claims,0)=0 THEN 'no_mature_history'
            WHEN p.january_mature_redemptions=0 THEN 'mature_no_redemption'
            ELSE 'mature_with_redemption' END AS prior_redemption_band
FROM tianchi_coupon.dev_claims c
LEFT JOIN tianchi_coupon.january_user_profile p ON p.user_id=c.user_id;

CREATE OR REPLACE VIEW tianchi_coupon.dev_user_claim_summary AS
SELECT prior_claim_band,COUNT(*) AS receipts,COUNT(DISTINCT user_id) AS users,
       SUM(redeemed_15d) AS redeemed_15d,AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.dev_user_segments GROUP BY prior_claim_band;

CREATE OR REPLACE VIEW tianchi_coupon.dev_user_redemption_summary AS
SELECT prior_redemption_band,COUNT(*) AS receipts,COUNT(DISTINCT user_id) AS users,
       SUM(redeemed_15d) AS redeemed_15d,AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.dev_user_segments GROUP BY prior_redemption_band;

CREATE OR REPLACE VIEW tianchi_coupon.dev_user_month_summary AS
SELECT receipt_month,prior_redemption_band,COUNT(*) AS receipts,
       COUNT(DISTINCT user_id) AS users,SUM(redeemed_15d) AS redeemed_15d,
       AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.dev_user_segments GROUP BY receipt_month,prior_redemption_band;

CREATE OR REPLACE VIEW tianchi_coupon.dev_merchant_summary AS
SELECT merchant_id,COUNT(*) AS receipts,COUNT(DISTINCT user_id) AS users,
       SUM(redeemed_15d) AS redeemed_15d,AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.dev_claims GROUP BY merchant_id;

CREATE OR REPLACE VIEW tianchi_coupon.dev_merchant_month_summary AS
SELECT merchant_id,receipt_month,COUNT(*) AS receipts,SUM(redeemed_15d) AS redeemed_15d,
       AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.dev_claims GROUP BY merchant_id,receipt_month;

CREATE OR REPLACE VIEW tianchi_coupon.dev_distance_month_summary AS
SELECT receipt_month,distance_band,COUNT(*) AS receipts,COUNT(DISTINCT user_id) AS users,
       SUM(redeemed_15d) AS redeemed_15d,AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.dev_claims GROUP BY receipt_month,distance_band;

CREATE OR REPLACE VIEW tianchi_coupon.dev_discount_summary AS
SELECT discount_type,COUNT(*) AS receipts,SUM(redeemed_15d) AS redeemed_15d,
       AVG(redeemed_15d::numeric) AS redemption_rate_15d
FROM tianchi_coupon.dev_claims GROUP BY discount_type;

-- 同商户、同月份、同距离分组比较券类型。每种券>=20是项目分析门槛，不是行业标准。
CREATE OR REPLACE VIEW tianchi_coupon.dev_discount_overlap AS
WITH counts AS (
    SELECT merchant_id,receipt_month,distance_band,
           COUNT(*) FILTER (WHERE discount_type='direct') AS direct_n,
           COUNT(*) FILTER (WHERE discount_type='threshold') AS threshold_n,
           COALESCE(SUM(redeemed_15d) FILTER (WHERE discount_type='direct'),0) AS direct_y,
           COALESCE(SUM(redeemed_15d) FILTER (WHERE discount_type='threshold'),0) AS threshold_y
    FROM tianchi_coupon.dev_claims GROUP BY merchant_id,receipt_month,distance_band
)
SELECT *,direct_y::numeric/direct_n AS direct_rate,
       threshold_y::numeric/threshold_n AS threshold_rate,
       direct_y::numeric/direct_n-threshold_y::numeric/threshold_n AS rate_difference
FROM counts WHERE direct_n>=20 AND threshold_n>=20;

-- 可直接在DBeaver运行，验证画像JOIN没有扩张。
SELECT (SELECT COUNT(*) FROM tianchi_coupon.dev_claims) AS before_join,
       (SELECT COUNT(*) FROM tianchi_coupon.dev_user_segments) AS after_join;
SELECT * FROM tianchi_coupon.dev_user_redemption_summary ORDER BY prior_redemption_band;
SELECT * FROM tianchi_coupon.dev_merchant_summary WHERE receipts>=1000
ORDER BY redemption_rate_15d DESC,merchant_id LIMIT 10;
