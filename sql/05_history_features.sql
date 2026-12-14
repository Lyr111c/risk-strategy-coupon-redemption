-- 全量历史，抽样1000个当前领券记录；不是截取1000行当作全部历史。
-- feature_sample_ids 由 loader 导入，与 Python 样本完全一致。
-- 数据精度为日期：仅使用严格早于当前领取日期的历史，同日顺序未知。
CREATE OR REPLACE VIEW tianchi_coupon.features_sample AS
SELECT c.row_id,c.user_id,c.date_received,
       hc.claim_cnt_7d,hc.claim_cnt_30d,
       ct.observed_consumption_cnt_30d,
       mh.mature_history_receipts,mh.mature_history_redemption_rate
FROM tianchi_coupon.offline_clean c
JOIN tianchi_coupon.feature_sample_ids s ON s.row_id=c.row_id
CROSS JOIN LATERAL (
    SELECT COUNT(*) FILTER (WHERE h.date_received>=c.date_received-7) AS claim_cnt_7d,
           COUNT(*) AS claim_cnt_30d
    FROM tianchi_coupon.offline_clean h
    WHERE h.user_id=c.user_id AND h.has_coupon_receipt
      AND h.date_received>=c.date_received-30 AND h.date_received<c.date_received
) hc
CROSS JOIN LATERAL (
    SELECT COUNT(*) AS observed_consumption_cnt_30d
    FROM tianchi_coupon.offline_clean h
    WHERE h.user_id=c.user_id AND h.date_consumed>=c.date_received-30
      AND h.date_consumed<c.date_received
) ct
CROSS JOIN LATERAL (
    SELECT COUNT(*) AS mature_history_receipts,
           AVG(h.redeemed_15d::numeric) AS mature_history_redemption_rate
    FROM tianchi_coupon.offline_clean h
    WHERE h.user_id=c.user_id AND h.has_coupon_receipt
      AND h.date_received<c.date_received AND h.label_ready_date<c.date_received
) mh;
SELECT * FROM tianchi_coupon.features_sample ORDER BY row_id LIMIT 20;
