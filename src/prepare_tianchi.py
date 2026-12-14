"""Reproducible initial audit, cleaning, metrics and point-in-time sample.

No risk labels are invented. Raw rows remain unchanged; row_id is a source row key.
Run from any directory: python src/prepare_tianchi.py
"""
from pathlib import Path
import hashlib
import json
import platform
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ['User_id', 'Merchant_id', 'Coupon_id', 'Discount_rate', 'Distance', 'Date_received', 'Date']


def write_table(df, name):
    path = ROOT / 'reports' / 'tables' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding='utf-8')


def main():
    cfg = json.loads((ROOT / 'config/project.json').read_text(encoding='utf-8'))
    raw_path = ROOT / cfg['raw_file']
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    raw = pd.read_csv(raw_path, dtype='string', keep_default_na=False)
    if list(raw.columns) != COLS:
        raise ValueError(f'Unexpected columns: {list(raw.columns)}')
    x = raw.replace({'null': pd.NA, '': pd.NA})
    df = pd.DataFrame({'row_id': np.arange(1, len(raw) + 1)})
    checks = []

    def check(name, count, severity='error'):
        checks.append({'check': name, 'affected_rows': int(count), 'severity': severity})

    for original, cleaned in [('User_id', 'user_id'), ('Merchant_id', 'merchant_id'), ('Coupon_id', 'coupon_id'), ('Distance', 'distance')]:
        number = pd.to_numeric(x[original], errors='coerce')
        check(f'invalid_numeric_{cleaned}', (x[original].notna() & number.isna()).sum())
        if (number.dropna() % 1 != 0).any():
            raise ValueError(f'Non-integral identifier or distance: {original}')
        df[cleaned] = number.astype('Int64')
    for original, cleaned in [('Date_received', 'date_received'), ('Date', 'date_consumed')]:
        parsed = pd.to_datetime(x[original], format='%Y%m%d', errors='coerce')
        check(f'invalid_date_{cleaned}', (x[original].notna() & parsed.isna()).sum())
        df[cleaned] = parsed
    df['discount_raw'] = x['Discount_rate']
    parts = x['Discount_rate'].str.extract(r'^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$')
    df['min_spend'] = pd.to_numeric(parts[0], errors='coerce')
    df['reduction'] = pd.to_numeric(parts[1], errors='coerce')
    direct = pd.to_numeric(x['Discount_rate'], errors='coerce')
    full_valid = df['min_spend'].gt(0) & df['reduction'].gt(0) & df['reduction'].le(df['min_spend'])
    direct_valid = direct.gt(0) & direct.le(1)
    df['discount_type'] = np.select([full_valid.fillna(False), direct_valid.fillna(False)], ['threshold', 'direct'], default='missing')
    df['pay_ratio'] = direct.where(direct_valid).astype('Float64')
    df.loc[full_valid.fillna(False), 'pay_ratio'] = 1 - df.loc[full_valid.fillna(False), 'reduction'] / df.loc[full_valid.fillna(False), 'min_spend']
    # Threshold ratio applies at the threshold only, not an actual order discount ratio.
    check('invalid_discount', (x['Discount_rate'].notna() & ~(full_valid | direct_valid).fillna(False)).sum())
    check('missing_user_or_merchant', (df.user_id.isna() | df.merchant_id.isna()).sum())
    check('negative_distance', df.distance.lt(0).sum())
    check('coupon_receipt_mismatch', (df.coupon_id.notna() ^ df.date_received.notna()).sum())
    check('coupon_discount_mismatch', (df.coupon_id.notna() ^ df.discount_raw.notna()).sum())
    check('consumption_before_receipt', (df.date_consumed < df.date_received).sum())
    end = pd.Timestamp(cfg['observation_end'])
    check('date_after_observation_end', (df.date_received.gt(end) | df.date_consumed.gt(end)).sum())
    df['is_exact_duplicate'] = raw.duplicated(keep='first')
    check('exact_duplicate_extra_rows', df.is_exact_duplicate.sum(), 'warning')
    check('missing_distance', df.distance.isna().sum(), 'info')
    df['has_coupon_receipt'] = df.coupon_id.notna() & df.date_received.notna()
    df['days_to_consume'] = (df.date_consumed - df.date_received).dt.days.astype('Int64')
    df['label_ready_date'] = df.date_received + pd.Timedelta(days=cfg['label_days'])
    df['label_mature'] = df.has_coupon_receipt & df.label_ready_date.le(end)
    df['redeemed_15d'] = pd.Series(pd.NA, index=df.index, dtype='Int64')
    positive = df.days_to_consume.between(0, cfg['label_days']).fillna(False)
    df.loc[df.label_mature, 'redeemed_15d'] = positive.loc[df.label_mature].astype('int64')
    df['record_type'] = np.select([
        (df.has_coupon_receipt & df.date_consumed.notna()).to_numpy(),
        df.has_coupon_receipt.to_numpy(),
        (df.coupon_id.isna() & df.date_consumed.notna()).to_numpy()
    ], ['coupon_consumed', 'coupon_not_observed_consumed', 'no_coupon_consumption'], default='other')
    check('unclassified_records', df.record_type.eq('other').sum(), 'warning')
    write_table(pd.DataFrame(checks), 'quality_checks.csv')
    fatal = [c for c in checks if c['severity'] == 'error' and c['affected_rows']]
    if fatal:
        raise ValueError(f'Data quality requires review: {fatal}')
    output = ROOT / 'data/processed/tianchi_offline_clean.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False, date_format='%Y-%m-%d', encoding='utf-8')
    claims = df.loc[df.has_coupon_receipt].copy()
    mature = claims.loc[claims.label_mature].copy()
    mature['receipt_month'] = mature.date_received.dt.strftime('%Y-%m')
    mature['distance_band'] = pd.cut(mature.distance.astype('float64'), [-1, 0, 2, 5, 10, float('inf')], labels=['0', '1-2', '3-5', '6-10', '>10']).astype('string').fillna('missing')

    def summarize(frame, group):
        result = frame.groupby(group, dropna=False).agg(receipts=('row_id', 'size'), redeemed_15d=('redeemed_15d', 'sum'), users=('user_id', 'nunique')).reset_index()
        result['redemption_rate_15d'] = result.redeemed_15d / result.receipts
        return result

    write_table(summarize(mature, 'receipt_month'), 'monthly_redemption.csv')
    write_table(summarize(mature, 'distance_band'), 'distance_redemption.csv')
    write_table(summarize(mature, 'discount_type'), 'discount_redemption.csv')
    sensitivity = []
    for name, frame in [('retain_all', mature), ('exact_duplicates_removed', mature.loc[~mature.is_exact_duplicate])]:
        sensitivity.append({'policy': name, 'receipts': len(frame), 'redeemed_15d': int(frame.redeemed_15d.sum()), 'redemption_rate_15d': float(frame.redeemed_15d.mean())})
    write_table(pd.DataFrame(sensitivity), 'duplicate_sensitivity.csv')
    # Sample drawn without looking at label; all raw history is retained for lookup.
    pool = claims.loc[claims.date_received.ge('2016-02-01')]
    sample = pool.sample(min(cfg['feature_sample_size'], len(pool)), random_state=cfg['seed']).sort_values('row_id')
    chosen_users = set(sample.user_id.astype(int))
    histories = {int(u): g for u, g in df.loc[df.user_id.isin(chosen_users)].groupby('user_id')}
    features = []
    for r in sample.itertuples():
        h = histories[int(r.user_id)]
        prior_claims = h.loc[h.has_coupon_receipt & h.date_received.lt(r.date_received)]
        prior_consumption = h.loc[h.date_consumed.notna() & h.date_consumed.lt(r.date_received)]
        eligible_labels = prior_claims.loc[prior_claims.label_ready_date.lt(r.date_received)]
        features.append({
            'row_id': r.row_id, 'user_id': r.user_id, 'date_received': r.date_received,
            'claim_cnt_7d': int(prior_claims.date_received.ge(r.date_received - pd.Timedelta(days=7)).sum()),
            'claim_cnt_30d': int(prior_claims.date_received.ge(r.date_received - pd.Timedelta(days=30)).sum()),
            'observed_consumption_cnt_30d': int(prior_consumption.date_consumed.ge(r.date_received - pd.Timedelta(days=30)).sum()),
            'mature_history_receipts': len(eligible_labels),
            'mature_history_redemption_rate': float(eligible_labels.redeemed_15d.mean()) if len(eligible_labels) else None,
        })
    feat = pd.DataFrame(features)
    feat.to_csv(ROOT / 'data/processed/features_sample.csv', index=False, date_format='%Y-%m-%d')
    sample[['row_id']].to_csv(ROOT / 'data/processed/feature_sample_ids.csv', index=False)
    # Independent list-of-records check for five sampled rows.
    audit = []
    for r in sample.head(5).itertuples():
        records = list(histories[int(r.user_id)].itertuples())
        ids = [q.row_id for q in records if q.has_coupon_receipt and r.date_received - pd.Timedelta(days=7) <= q.date_received < r.date_received]
        calculated = int(feat.loc[feat.row_id.eq(r.row_id), 'claim_cnt_7d'].iloc[0])
        assert len(ids) == calculated
        audit.append({'row_id': r.row_id, 'date_received': str(r.date_received.date()), 'history_row_ids': json.dumps(ids), 'list_count': len(ids), 'pandas_count': calculated, 'matches': True})
    write_table(pd.DataFrame(audit), 'feature_spot_checks.csv')
    profile = {
        'source_file': cfg['raw_file'], 'sha256': digest, 'file_bytes': raw_path.stat().st_size,
        'raw_rows': len(raw), 'columns': COLS,
        'unique_users': int(df.user_id.nunique()), 'unique_merchants': int(df.merchant_id.nunique()),
        'coupon_receipts': len(claims), 'mature_receipts': len(mature),
        'redeemed_15d': int(mature.redeemed_15d.sum()), 'redemption_rate_15d': float(mature.redeemed_15d.mean()),
        'extra_exact_duplicates': int(df.is_exact_duplicate.sum()),
        'receipt_start': str(claims.date_received.min().date()), 'receipt_end': str(claims.date_received.max().date()),
        'consumption_start': str(df.date_consumed.min().date()), 'consumption_end': str(df.date_consumed.max().date()),
        'observation_end_assumption': cfg['observation_end'], 'feature_sample_rows': len(feat),
        'record_type_counts': {str(k): int(v) for k,v in df.record_type.value_counts().items()},
        'environment': {'python': sys.version.split()[0], 'pandas': pd.__version__, 'numpy': np.__version__, 'platform': platform.platform()},
        'postgresql_import_status': 'not_completed_authentication_required',
    }
    (ROOT / 'reports/data_profile.json').write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = [f'| {r.receipt_month} | {r.receipts:,} | {int(r.redeemed_15d):,} | {r.redemption_rate_15d:.2%} |' for r in summarize(mature, 'receipt_month').itertuples()]
    report = f'''# 第一轮数据检查与核销分析

## 数据是否满足需求

本地文件包含 {len(raw):,} 行、7 列，满足优惠券领取与核销分析的启动需求，无需额外下载。它没有欺诈标签、设备/IP、订单金额、注册时间；不支持原计划的优惠券滥用策略效果评估。

## 已核对的主要指标

- 用户数：{profile['unique_users']:,}；商户数：{profile['unique_merchants']:,}。
- 领券记录数：{len(claims):,}，不是领券人数，也不是唯一优惠券实例数。
- 成熟领券记录：{len(mature):,}；15 天内核销：{profile['redeemed_15d']:,}；核销率：{profile['redemption_rate_15d']:.2%}。
- 额外完全重复行：{profile['extra_exact_duplicates']:,}，主分析保留；替代口径见 duplicate_sensitivity.csv。
- 缺失 Distance：{int(df.distance.isna().sum()):,} 行。缺失单独分组，不填成距离 0。

## 按领取月份观察

| 领取月份 | 成熟领券记录 | 15天核销记录 | 核销率 |
|---|---:|---:|---:|
{chr(10).join(rows)}

这些是描述性差异，不能归因为折扣或距离的因果效果；月份的用户、商户与活动组成可能不同。6 月只包含截至 15 日的领取记录，不应比较总量后声称整月活动减少。

## 指标口径与局限

样本为存在 Coupon_id 和 Date_received 的原始行。以 2016-06-30 为观察截止日的项目假设，领取日 +15 天不晚于截止日才纳入。标签为消费日期减领取日期在 [0,15] 天内；同日核销计为成功。一个原始行用 row_id 标识，不假定存在业务唯一领券编号。

非核销不等于欺诈；商户、券类型、距离等分层均需关注样本量。没有订单金额，满减券的 pay_ratio 仅为门槛金额处的实付比例，不能当作本单真实优惠比例。原始文件不改动，哈希写在 data_profile.json。

## 已完成与下一步

已完成：全量字段与质量检查、清洗文件、月度/距离/折扣类型分析、重复敏感性比较、1000 行历史特征样本、5 行独立列表核对。

数据库导入尚未完成：PostgreSQL 运行中，但命令行需要认证，DBeaver 窗口控制失败。sql/ 中已提供建表、清洗视图、分析和特征查询；认证完成后核对 SQL 与 Python 结果。

下一步：完成 PostgreSQL 导入与核对，独立重写 3 道基础 SQL，再检查用户/商户分层核销差异。模型安排在数据与特征验收之后。
'''
    (ROOT / 'reports/01_initial_report.md').write_text(report, encoding='utf-8')
    print(json.dumps(profile, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
