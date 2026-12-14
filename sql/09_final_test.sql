-- 最终测试预测导入后运行；不从测试结果重新选阈值。
CREATE TABLE IF NOT EXISTS tianchi_coupon.test_predictions_v1 (
    row_id bigint PRIMARY KEY REFERENCES tianchi_coupon.offline_raw(row_id),
    user_id bigint NOT NULL,
    merchant_id bigint NOT NULL,
    date_received date NOT NULL,
    redeemed_15d integer NOT NULL CHECK(redeemed_15d IN (0,1)),
    constant_probability double precision NOT NULL,
    static_probability double precision NOT NULL,
    history_probability double precision NOT NULL,
    history_threshold_selected boolean NOT NULL,
    history_daily_top10_selected boolean NOT NULL,
    seen_training_user boolean NOT NULL
);

-- 按既定阈值：分母为六月全部成熟领券记录。
SELECT COUNT(*) AS records,SUM(redeemed_15d) AS positive,
       AVG(redeemed_15d::numeric) AS base_rate,
       COUNT(*) FILTER(WHERE history_threshold_selected) AS selected,
       AVG(redeemed_15d::numeric) FILTER(WHERE history_threshold_selected) AS selected_redemption_rate,
       SUM(redeemed_15d) FILTER(WHERE history_threshold_selected)::numeric/NULLIF(SUM(redeemed_15d),0) AS recall
FROM tianchi_coupon.test_predictions_v1;

SELECT date_received,COUNT(*) AS records,
       COUNT(*) FILTER(WHERE history_threshold_selected) AS threshold_selected,
       COUNT(*) FILTER(WHERE history_daily_top10_selected) AS top10_selected,
       AVG(redeemed_15d::numeric) FILTER(WHERE history_daily_top10_selected) AS top10_precision
FROM tianchi_coupon.test_predictions_v1 GROUP BY date_received ORDER BY date_received;

SELECT seen_training_user,COUNT(*) AS records,
       AVG(redeemed_15d::numeric) AS base_rate,
       AVG(redeemed_15d::numeric) FILTER(WHERE history_daily_top10_selected) AS selected_redemption_rate
FROM tianchi_coupon.test_predictions_v1 GROUP BY seen_training_user;
