"""Development-only segmentation, SQL/Pandas reconciliation and report.
Uses existing database. Auth is supplied by caller; credentials are never saved.
"""
from pathlib import Path
from io import StringIO
import argparse
import hashlib
import json
import os
import subprocess
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/tables'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--psql', default=r'C:\Program Files\PostgreSQL\18\bin\psql.exe')
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', default='5432')
    parser.add_argument('--database', default='postgres')
    parser.add_argument('--user', default='postgres')
    args = parser.parse_args()
    cmd = [args.psql,'-X','-w','-v','ON_ERROR_STOP=1','-h',args.host,'-p',args.port,'-d',args.database,'-U',args.user]

    def execute(sql):
        result = subprocess.run(cmd,input=sql,capture_output=True,text=True,encoding='utf-8',cwd=ROOT,env={**os.environ,'PGCLIENTENCODING':'UTF8'})
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        return result.stdout.strip()

    def query(sql):
        return pd.read_csv(StringIO(execute(f'COPY ({sql}) TO STDOUT WITH (FORMAT CSV,HEADER TRUE);')))

    cfg = json.loads((ROOT/'config/project.json').read_text(encoding='utf-8'))
    profile = json.loads((ROOT/'reports/data_profile.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((ROOT/cfg['raw_file']).read_bytes()).hexdigest()==profile['sha256']
    assert profile['postgresql_import_status']=='completed_and_verified'
    execute((ROOT/'sql/06_segmentation.sql').read_text(encoding='utf-8'))
    views = {
        'dev_user_claim_summary':['prior_claim_band'],
        'dev_user_redemption_summary':['prior_redemption_band'],
        'dev_user_month_summary':['receipt_month','prior_redemption_band'],
        'dev_merchant_summary':['merchant_id'],
        'dev_merchant_month_summary':['merchant_id','receipt_month'],
        'dev_distance_month_summary':['receipt_month','distance_band'],
        'dev_discount_summary':['discount_type'],
        'dev_discount_overlap':['merchant_id','receipt_month','distance_band'],
    }
    tables = {}
    for view, keys in views.items():
        tables[view] = query(f'SELECT * FROM tianchi_coupon.{view} ORDER BY '+','.join(keys))
        tables[view].to_csv(OUT/f'{view}.csv',index=False)
    print('Exported development segmentation views; independently reconciling with Pandas...',flush=True)
    x = pd.read_csv(ROOT/'data/processed/tianchi_offline_clean.csv',parse_dates=['date_received','date_consumed','label_ready_date'])
    jan = x.loc[x.has_coupon_receipt & x.date_received.lt('2016-02-01')].copy()
    jan['mature_at_snapshot'] = jan.label_ready_date.lt('2016-02-01')
    jan['known_positive'] = jan.redeemed_15d.where(jan.mature_at_snapshot,0)
    prior = jan.groupby('user_id').agg(january_claims=('row_id','size'),january_mature_claims=('mature_at_snapshot','sum'),january_mature_redemptions=('known_positive','sum')).reset_index()
    dev = x.loc[x.label_mature & x.date_received.ge('2016-02-01') & x.date_received.lt('2016-04-01')].copy()
    d = dev.merge(prior,on='user_id',how='left',validate='many_to_one')
    assert len(d)==len(dev) and d.row_id.nunique()==len(dev)
    assert set(dev.row_id).isdisjoint(set(x.loc[x.date_received.ge('2016-06-01'),'row_id']))
    d['january_claims'] = d.january_claims.fillna(0)
    d['prior_claim_band'] = np.select([d.january_claims.eq(0),d.january_claims.eq(1),d.january_claims.le(3)],['0','1','2-3'],default='4+')
    d['prior_redemption_band'] = np.select([d.january_mature_claims.fillna(0).eq(0),d.january_mature_redemptions.fillna(0).eq(0)],['no_mature_history','mature_no_redemption'],default='mature_with_redemption')
    d['receipt_month'] = d.date_received.dt.strftime('%Y-%m')
    d['distance_band'] = np.select([d.distance.isna(),d.distance.eq(0),d.distance.le(2),d.distance.le(5)],['missing','0','1-2','3-5'],default='6-10')

    def summary(keys, users=True):
        spec={'receipts':('row_id','size')}
        if users:
            spec['users']=('user_id','nunique')
        spec['redeemed_15d']=('redeemed_15d','sum')
        r = d.groupby(keys,dropna=False).agg(**spec).reset_index()
        r['redemption_rate_15d']=r.redeemed_15d/r.receipts
        return r.sort_values(keys).reset_index(drop=True)

    for name, keys in views.items():
        if name=='dev_discount_overlap':
            continue
        actual=summary(keys,users=name not in ['dev_merchant_month_summary','dev_discount_summary'])
        actual=actual[tables[name].columns]
        pd.testing.assert_frame_equal(tables[name],actual,check_dtype=False,check_exact=False,atol=1e-12,rtol=1e-12)
    # Independent overlapping-strata reconstruction verifies denominators and weights.
    keys=['merchant_id','receipt_month','distance_band']
    strata=d.groupby(keys+['discount_type']).agg(n=('row_id','size'),y=('redeemed_15d','sum')).reset_index()
    direct=strata.loc[strata.discount_type.eq('direct'),keys+['n','y']].rename(columns={'n':'direct_n','y':'direct_y'})
    threshold=strata.loc[strata.discount_type.eq('threshold'),keys+['n','y']].rename(columns={'n':'threshold_n','y':'threshold_y'})
    overlap=direct.merge(threshold,on=keys,validate='one_to_one')
    overlap=overlap.loc[overlap.direct_n.ge(20)&overlap.threshold_n.ge(20)].copy()
    overlap['direct_rate']=overlap.direct_y/overlap.direct_n
    overlap['threshold_rate']=overlap.threshold_y/overlap.threshold_n
    overlap['rate_difference']=overlap.direct_rate-overlap.threshold_rate
    overlap=overlap.sort_values(keys).reset_index(drop=True)[tables['dev_discount_overlap'].columns]
    pd.testing.assert_frame_equal(tables['dev_discount_overlap'],overlap,check_dtype=False,check_exact=False,atol=1e-12,rtol=1e-12)

    merchants=tables['dev_merchant_summary'].sort_values(['receipts','merchant_id'],ascending=[False,True]).reset_index(drop=True)
    top10_share=float(merchants.head(10).receipts.sum()/len(d))
    top_rates=merchants.loc[merchants.receipts.ge(1000)].sort_values(['redemption_rate_15d','merchant_id'],ascending=[False,True])
    top_rates.head(10).to_csv(OUT/'dev_merchant_top10_min1000.csv',index=False)
    m=tables['dev_merchant_month_summary']
    feb=m.loc[m.receipt_month.eq('2016-02')].drop(columns='receipt_month')
    mar=m.loc[m.receipt_month.eq('2016-03')].drop(columns='receipt_month')
    stability=feb.merge(mar,on='merchant_id',suffixes=('_feb','_mar'),validate='one_to_one')
    stability=stability.loc[stability.receipts_feb.ge(200)&stability.receipts_mar.ge(200)].copy()
    stability['change_pp']=100*(stability.redemption_rate_15d_mar-stability.redemption_rate_15d_feb)
    stability.sort_values('merchant_id').to_csv(OUT/'dev_merchant_stability_min200.csv',index=False)
    rank_corr=float(stability.redemption_rate_15d_feb.rank().corr(stability.redemption_rate_15d_mar.rank())) if len(stability)>1 else None
    raw_discount=tables['dev_discount_summary'].set_index('discount_type')
    crude_gap=float(raw_discount.loc['direct','redemption_rate_15d']-raw_discount.loc['threshold','redemption_rate_15d'])
    standardized=None
    overlap_receipts=int((overlap.direct_n+overlap.threshold_n).sum())
    if len(overlap):
        w=(overlap.direct_n+overlap.threshold_n)/overlap_receipts
        standardized={'direct_rate':float((w*overlap.direct_rate).sum()),'threshold_rate':float((w*overlap.threshold_rate).sum()),'gap_pp':float(100*(w*overlap.rate_difference).sum()),
            'pooled_direct_rate':float(overlap.direct_y.sum()/overlap.direct_n.sum()),
            'pooled_threshold_rate':float(overlap.threshold_y.sum()/overlap.threshold_n.sum()),
            'direct_coverage':float(overlap.direct_n.sum()/raw_discount.loc['direct','receipts']),
            'threshold_coverage':float(overlap.threshold_n.sum()/raw_discount.loc['threshold','receipts'])}
    sensitivity=[]
    for policy,frame in [('retain_all',d),('exact_duplicates_removed',d.loc[~d.is_exact_duplicate])]:
        for band,g in frame.groupby('prior_redemption_band'):
            sensitivity.append({'policy':policy,'prior_redemption_band':band,'receipts':len(g),'redemption_rate_15d':float(g.redeemed_15d.mean())})
    # Removing current duplicates is descriptive sensitivity with the ORIGINAL fixed January profile.
    pd.DataFrame(sensitivity).to_csv(OUT/'dev_user_duplicate_sensitivity.csv',index=False)
    metrics={'period':['2016-02-01','2016-03-31'],'snapshot':'2016-02-01',
        'dev_receipts':len(d),'dev_users':int(d.user_id.nunique()),'dev_redemption_rate':float(d.redeemed_15d.mean()),
        'merchant_count':len(merchants),'merchant_top10_receipt_share':top10_share,
        'merchants_min1000':len(top_rates),'stable_comparison_merchants':len(stability),
        'merchant_month_rank_correlation':rank_corr,
        'median_abs_merchant_change_pp':float(stability.change_pp.abs().median()) if len(stability) else None,
        'raw_discount_gap_pp':100*crude_gap,'overlap_strata':len(overlap),
        'overlap_receipts':overlap_receipts,'overlap_receipt_share':overlap_receipts/len(d),
        'standardized_overlap':standardized,'verification':'8 SQL/Pandas tables matched; join grain retained; June excluded'}
    (ROOT/'reports/segmentation_profile.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')

    def markdown(frame, key, names=None):
        rows=[]
        for r in frame.itertuples():
            label=getattr(r,key)
            if names: label=names.get(label,label)
            rows.append(f'| {label} | {r.receipts:,} | {int(r.redeemed_15d):,} | {r.redemption_rate_15d:.2%} |')
        return '\n'.join(rows)

    user_names={'no_mature_history':'无成熟历史','mature_no_redemption':'成熟历史中未核销','mature_with_redemption':'成熟历史中曾核销'}
    prior_success=tables['dev_user_redemption_summary'].set_index('prior_redemption_band').loc['mature_with_redemption']
    overlap_text='没有达到门槛的共同分层，无法计算标准化比较。'
    if standardized:
        overlap_text=f"在{len(overlap)}个共同分层中，按每层两类券合计领券数赋予同一权重，直接折扣核销率为{standardized['direct_rate']:.2%}，满减为{standardized['threshold_rate']:.2%}，相差{standardized['gap_pp']:.2f}个百分点。共同分层仅覆盖开发集{overlap_receipts/len(d):.2%}的领券记录，不能外推全体。\n\n在同一个共同分层子集、尚未统一权重时，两类券的合并核销率分别为{standardized['pooled_direct_rate']:.2%}和{standardized['pooled_threshold_rate']:.2%}。该子集覆盖开发集直接折扣记录的{standardized['direct_coverage']:.2%}、满减记录的{standardized['threshold_coverage']:.2%}。选择子集和改变权重是两件事，应分开解释。"
    corr_text=f'{rank_corr:.3f}' if rank_corr is not None else '不可计算'
    report=f'''# 第二阶段：开发集用户与商户分层

## 本阶段完成了什么

只分析2016-02-01至03-31的成熟领券记录，共{len(d):,}条、{int(d.user_id.nunique()):,}个用户，15天核销率{d.redeemed_15d.mean():.2%}。SQL和Pandas独立实现的8张分组表核对一致，用户画像LEFT JOIN前后记录数一致。本轮未用验证或六月测试数据提出新策略。

## 用户历史能否解释差异

用户画像固定于2016-02-01开始，领取频次仅使用一月，历史核销只纳入领取日+15天严格早于该日的样本。没有成熟历史不等于没有领过券；无一月领券记录也不等于新注册用户。

| 一月成熟历史 | 开发集领券记录 | 15天核销 | 核销率 |
|---|---:|---:|---:|
{markdown(tables['dev_user_redemption_summary'],'prior_redemption_band',user_names)}

| 一月领券记录数 | 开发集领券记录 | 15天核销 | 核销率 |
|---|---:|---:|---:|
{markdown(tables['dev_user_claim_summary'],'prior_claim_band')}

月份拆分结果在dev_user_month_summary.csv。这里是领券记录加权率：同一用户多次领券会多次进入分母，不是每用户平均核销率。快照用于画像，不替代后续每个领券日期动态重算的特征。没有对高频用户赋予风险标签。

曾核销组只有{int(prior_success.users):,}个用户、{int(prior_success.receipts):,}条开发集领券记录，覆盖开发集{prior_success.receipts/len(d):.2%}。它的高核销率提示历史行为有预测价值，但无法代表大多数用户；下一阶段应显式保留缺少成熟历史的标志，而不是把历史核销率缺失填成真实0。

## 商户异质性与月度变化

开发集有{len(merchants):,}个商户，按领券记录数排序前10个商户占{top10_share:.2%}。至少1000条记录的商户有{len(top_rates)}个；门槛为项目分析约定，不能证明没有不确定性。

| 商户ID（至少1000条） | 领券记录 | 15天核销 | 核销率 |
|---|---:|---:|---:|
{markdown(top_rates.head(5),'merchant_id')}

比较二月和三月各至少200条记录的{len(stability)}个商户，月间核销率排名相关为{corr_text}（平均秩的Pearson相关，即Spearman口径）。排名不稳定时，全期间Top商户不能直接用于未来活动排序。商户月间变化也可能来自用户、券条件与活动组成改变，不代表商户服务质量改变。

## 券类型比较：需要可比样本

直接折扣与满减的开发集原始核销率差为{100*crude_gap:.2f}个百分点（直接折扣减满减）。进一步只保留同商户、同领取月份、同距离组内两种券各至少20条的分层。

{overlap_text}

这不是随机实验或因果效果，也没有控制全部用户偏好。全开发集原始差异和局部标准化差异属于不同总体，不能把两者之差解释为“消除了多少偏差”。模型可以纳入券类型，但不能据此断言把满减改成直接折扣会提高多少核销率。

## 重复记录和不确定性

主分析保留重复行。dev_user_duplicate_sensitivity.csv比较当前开发集行保留/去重结果，一月画像保持原口径；这是当前样本的敏感性，不是全历史去重特征实验。用户、商户的重复观测相关，未给出假定记录独立的置信区间或显著性结论。

## 已准备的下一步

1. 全量构建逐领取日期的用户/商户7天、30天领券次数，已观察消费记录数，以及截至当时成熟历史核销率；严格排除同日与未来信息。
2. 在预定时间切分下比较常数概率与Logistic Regression，预处理只拟合开发集；在验证集选阈值或触达量约束，六月留作最终测试。
3. 优先看历史核销、商户及距离特征是否带来增益；失败结论也保留。触达效果需实验，核销模型不是风控标签模型。

## 复现

认证由进程环境或pgpass提供，运行 `python src/analyze_segments.py`。DBeaver可直接执行sql/06_segmentation.sql，视图均在tianchi_coupon schema。本阶段结果表位于reports/tables/dev_*.csv，运行记录为segmentation_profile.json。
'''
    (ROOT/'reports/02_segmentation_report.md').write_text(report,encoding='utf-8')
    print(json.dumps(metrics,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
