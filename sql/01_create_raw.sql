-- DBeaver 可直接执行；不删除任何已有表。
CREATE SCHEMA IF NOT EXISTS tianchi_coupon;
CREATE TABLE IF NOT EXISTS tianchi_coupon.offline_raw (
    row_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id_text text NOT NULL,
    merchant_id_text text NOT NULL,
    coupon_id_text text NOT NULL,
    discount_rate_text text NOT NULL,
    distance_text text NOT NULL,
    date_received_text text NOT NULL,
    date_consumed_text text NOT NULL
);
COMMENT ON TABLE tianchi_coupon.offline_raw IS
    '天池原始行，row_id为CSV行顺序代理键，不是订单号或唯一领券号；重复行保留';
