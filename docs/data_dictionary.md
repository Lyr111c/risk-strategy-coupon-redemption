# 数据字典

来源：data/external/tianchi/ccf_offline_stage1_train.csv，原始字段已实际核验。原始字符串null表示缺失，清洗后转为数据库NULL/Pandas缺失值。

| 清洗字段 | 类型 | 含义与注意事项 |
|---|---|---|
| row_id | bigint | 从1开始的CSV行顺序，用于复现与核对；不具有业务唯一交易含义 |
| user_id | bigint | 用户ID；只作关联键，不作连续数值特征 |
| merchant_id | bigint | 商户ID；不是地址或设备 |
| coupon_id | nullable bigint | 券ID；不可当作唯一发券实例 |
| discount_raw | nullable text | 原始折扣字符串，保留原值 |
| distance | nullable integer | 原始距离字段；现阶段按数据取值分层，不自行补精确距离或位置 |
| date_received | nullable date | 领取日期；无小时级事件顺序 |
| date_consumed | nullable date | 消费日期；可能是无券消费或晚于15天的用券消费 |
| discount_type | text | threshold满减、direct直接折扣、missing无折扣信息 |
| min_spend | nullable numeric | 满减门槛金额 |
| reduction | nullable numeric | 满减优惠金额；不是实际已发生补贴支出 |
| pay_ratio | nullable numeric | 直接折扣的实付比例；满减券为1-减免/门槛，仅在门槛金额处成立 |
| is_exact_duplicate | boolean | 与此前原始行完全相同；主分析不删除 |
| has_coupon_receipt | boolean | 同时有券ID与领取日期 |
| days_to_consume | nullable integer | 消费日期减领取日期 |
| label_ready_date | nullable date | 领取日期+15天；完整观察该日结束后才视为成熟 |
| label_mature | boolean | 有领券记录且标签窗口不晚于观察截止日 |
| redeemed_15d | nullable integer | 成熟样本中0–15天核销为1，否则0；未成熟或非领券行为缺失 |
| record_type | text | 用券消费、未观察到消费的领券、无券消费、其他 |

## 五个历史特征

| 特征 | 历史集合/口径 |
|---|---|
| claim_cnt_7d | 同用户领取日期处于[t-7天,t)的领券行数 |
| claim_cnt_30d | 同用户领取日期处于[t-30天,t)的领券行数 |
| observed_consumption_cnt_30d | 同用户消费日期处于[t-30天,t)的消费记录行数，不声称为唯一订单数 |
| mature_history_receipts | 同用户领取日+15天严格早于t的历史领券行数 |
| mature_history_redemption_rate | 上述成熟历史领券的15天核销率；无历史为NULL |

这些是历史记录计数，重复记录保留。若后续切换去重口径，应同时重算当前样本和全部历史。
