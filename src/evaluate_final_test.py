"""Score the frozen baseline_v1 once. Never fit or tune on June labels.
Outputs are cached before reporting so a reporting repair need not rescore.
"""
from pathlib import Path
from io import StringIO
from datetime import datetime,timezone
import argparse
import hashlib
import json
import os
import subprocess
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,log_loss

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
TABLES=ROOT/'reports/tables'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-from-cache',action='store_true')
    args=parser.parse_args()
    state_path=ROOT/'reports/test_run_v1.json'
    resume=False
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding='utf-8'))
        if state.get('status')=='completed':
            print('Final test already completed. Read existing reports; no re-evaluation performed.')
            return
        if not args.resume_from_cache or not (ROOT/'data/processed/final_test_scored_v1.csv').exists():
            raise RuntimeError('A previous test attempt accessed June data; repair using cached outputs and document it, do not silently restart.')
        resume=True
    frozen_path=ROOT/'config/frozen_baseline_v1.json'
    frozen=json.loads(frozen_path.read_text(encoding='utf-8'))
    plan=frozen['plan']
    cfg=json.loads((ROOT/'config/project.json').read_text(encoding='utf-8'))
    for path,expected in [(ROOT/cfg['raw_file'],frozen['raw_sha256']),
                          (ROOT/'sql/07_full_history_features.sql',frozen['feature_sql_sha256']),
                          (ROOT/'src/train_baseline.py',frozen['training_script_sha256'])]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,f'Frozen source changed: {path.name}'
    artifacts={}
    for name,expected in frozen['models_sha256'].items():
        path=ROOT/f'models/{name}_v1.joblib'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
        artifacts[name]=joblib.load(path)
    assert artifacts[frozen['selected_model']]['feature_columns']==frozen['feature_columns']
    thresholds=pd.read_csv(TABLES/'validation_model_comparison_v1.csv',float_precision='round_trip').set_index('model').frozen_threshold.to_dict()
    assert thresholds[frozen['selected_model']]==frozen['threshold']
    cmd=[r'C:\Program Files\PostgreSQL\18\bin\psql.exe','-X','-w','-v','ON_ERROR_STOP=1','-h','localhost','-p','5432','-d','postgres','-U','postgres']

    def execute(sql):
        result=subprocess.run(cmd,input=sql,capture_output=True,text=True,encoding='utf-8',cwd=ROOT,env={**os.environ,'PGCLIENTENCODING':'UTF8'})
        if result.returncode: raise RuntimeError(result.stderr.strip())
        return result.stdout.strip()

    def query(sql):
        return pd.read_csv(StringIO(execute(f'COPY ({sql}) TO STDOUT WITH (FORMAT CSV,HEADER TRUE);')))

    # Check auth before marking any final-label access.
    execute('SELECT 1;')
    initial_state={'status':'started','accessed_at_utc':datetime.now(timezone.utc).isoformat(),
        'frozen_config_sha256':hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
        'evaluator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'test_period':plan['test_receipts_reserved'],'selected_model':frozen['selected_model'],
        'threshold':frozen['threshold'],'model_refit':False,'threshold_reselected':False}
    if not resume:
        state=initial_state
        state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    else:
        assert state['frozen_config_sha256']==initial_state['frozen_config_sha256']
        state['report_recovery']={'reason':'PostgreSQL t/f text required explicit boolean conversion for duplicate sensitivity',
            'source':'cached final_test_scored_v1.csv; June raw query not repeated',
            'repair_evaluator_sha256':initial_state['evaluator_sha256'],
            'model_refit':False,'threshold_reselected':False,
            'static_score_reconstructed_from_cached_features':True}
        state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Resuming report from cached June scores...' if resume else 'Verified frozen hashes. Querying June test and scoring saved models...',flush=True)
    if resume:
        d=pd.read_csv(ROOT/'data/processed/final_test_scored_v1.csv',float_precision='round_trip')
    else:
        d=query('''SELECT f.*,c.redeemed_15d,c.label_ready_date,c.discount_raw,c.is_exact_duplicate
       FROM tianchi_coupon.features_full_v1 f JOIN tianchi_coupon.offline_clean c USING(row_id)
       WHERE f.date_received BETWEEN DATE '2016-06-01' AND DATE '2016-06-15' ORDER BY f.row_id''')
    duplicate_tokens=d.is_exact_duplicate.astype('string').str.lower()
    assert duplicate_tokens.isin(['t','f','true','false']).all()
    d['is_exact_duplicate']=duplicate_tokens.isin(['t','true'])
    d['date_received']=pd.to_datetime(d.date_received);d['label_ready_date']=pd.to_datetime(d.label_ready_date)
    assert d.row_id.nunique()==len(d) and d.redeemed_15d.notna().all()
    assert d.label_ready_date.le(cfg['observation_end']).all()
    train_users=query("SELECT DISTINCT user_id FROM tianchi_coupon.offline_clean WHERE date_received BETWEEN DATE '2016-02-01' AND DATE '2016-03-31'")
    train_merchants=query("SELECT DISTINCT merchant_id FROM tianchi_coupon.offline_clean WHERE date_received BETWEEN DATE '2016-02-01' AND DATE '2016-03-31'")
    d['seen_training_user']=d.user_id.isin(train_users.user_id)
    d['seen_training_merchant']=d.merchant_id.isin(train_merchants.merchant_id)
    counts=[f'{e}_{f}' for e in ['user','merchant'] for f in ['claim_cnt_7d','claim_cnt_30d','consumption_cnt_30d','mature_history_receipts']]
    for c in counts:d[f'log1p_{c}']=np.log1p(d[c])
    y=d.redeemed_15d.to_numpy(dtype=int)
    scores={'constant':np.full(len(d),frozen['constant_probability'])}
    for name,artifact in artifacts.items():
        if resume and name==frozen['selected_model']:
            scores[name]=d.selected_probability.to_numpy()
        else:
            scores[name]=artifact['pipeline'].predict_proba(d[artifact['feature_columns']])[:,1]
    selected_name=frozen['selected_model']
    ties=pd.util.hash_pandas_object(d.row_id.astype('string')+'_'+str(plan['random_seed']),index=False).to_numpy()
    top_masks={};threshold_masks={};daily=[];results=[]

    def selection_metrics(mask,yy,frame):
        count=int(mask.sum());tp=int(yy[mask].sum());pos=int(yy.sum())
        fp=count-tp;fn=pos-tp;tn=len(yy)-tp-fp-fn
        return {'selected':count,'selected_users':int(frame.loc[mask,'user_id'].nunique()),
            'hit_rate':count/len(yy),'precision':tp/count if count else None,
            'recall':tp/pos if pos else None,'tp':tp,'fp':fp,'fn':fn,'tn':tn}

    for name,prob in scores.items():
        top=np.zeros(len(d),dtype=bool)
        fixed=prob>=thresholds[name]
        for day,idx in d.groupby('date_received').indices.items():
            budget=int(np.floor(len(idx)*plan['ranking_budget_fraction']))
            ranking=idx[np.lexsort((ties[idx],-prob[idx]))]
            top[ranking[:budget]]=True
            day_frame=d.iloc[idx].reset_index(drop=True)
            for policy,mask in [('daily_top10',np.isin(idx,ranking[:budget])),('fixed_threshold',fixed[idx])]:
                daily.append({'model':name,'policy':policy,'date':str(day.date()),'records':len(idx),'base_rate':float(y[idx].mean()),**selection_metrics(mask,y[idx],day_frame)})
        top_masks[name]=top;threshold_masks[name]=fixed
        base={'model':name,'records':len(d),'positive':int(y.sum()),'base_rate':float(y.mean()),
              'average_precision':float(average_precision_score(y,prob)),
              'roc_auc':float(roc_auc_score(y,prob)),'brier_score':float(brier_score_loss(y,prob)),
              'log_loss':float(log_loss(y,prob,labels=[0,1])),'mean_probability':float(prob.mean()),
              'frozen_threshold':thresholds[name]}
        for prefix,mask in [('daily_top10',top),('fixed_threshold',fixed)]:
            base.update({f'{prefix}_{k}':v for k,v in selection_metrics(mask,y,d).items()})
        results.append(base)
    metrics=pd.DataFrame(results)
    if resume:
        previous=pd.read_csv(TABLES/'final_test_model_comparison_v1.csv',float_precision='round_trip')
        pd.testing.assert_frame_equal(previous,metrics,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
        state['report_recovery']['all_model_metrics_match_initial_attempt']=True
    metrics.to_csv(TABLES/'final_test_model_comparison_v1.csv',index=False)
    pd.DataFrame(daily).to_csv(TABLES/'final_test_daily_metrics_v1.csv',index=False)
    d['selected_probability']=scores[selected_name]
    d['threshold_selected']=threshold_masks[selected_name]
    d['top10_selected']=top_masks[selected_name]
    # Persist scores before further analyses, including source context for repair/review.
    d.to_csv(ROOT/'data/processed/final_test_scored_v1.csv',index=False)
    groups={
        'seen_training_user':d.seen_training_user,'unseen_training_user':~d.seen_training_user,
        'seen_training_merchant':d.seen_training_merchant,'unseen_training_merchant':~d.seen_training_merchant,
        'distance_missing':d.distance.isna(),'distance_observed':d.distance.notna(),
        'no_user_mature_history':d.user_no_mature_history.eq(1),'has_user_mature_history':d.user_no_mature_history.eq(0)}
    subgroup=[]
    for name,mask in groups.items():
        sub=d.loc[mask].reset_index(drop=True);yy=y[mask];prob=scores[selected_name][mask]
        if not len(sub):continue
        row={'group':name,'records':len(sub),'users':int(sub.user_id.nunique()),'base_rate':float(yy.mean()),
             'average_precision':float(average_precision_score(yy,prob)) if yy.sum() else None,
             'roc_auc':float(roc_auc_score(yy,prob)) if len(np.unique(yy))==2 else None}
        for prefix,col in [('daily_top10','top10_selected'),('fixed_threshold','threshold_selected')]:
            row.update({f'{prefix}_{k}':v for k,v in selection_metrics(sub[col].to_numpy(),yy,sub).items()})
        subgroup.append(row)
    pd.DataFrame(subgroup).to_csv(TABLES/'final_test_groups_v1.csv',index=False)
    d['probability_band']=pd.cut(d.selected_probability,[0,.05,.1,.2,.4,.6,1],include_lowest=True)
    calibration=d.groupby('probability_band',observed=True).agg(records=('row_id','size'),mean_probability=('selected_probability','mean'),observed_redemption_rate=('redeemed_15d','mean')).reset_index()
    calibration.to_csv(TABLES/'final_test_calibration_v1.csv',index=False)
    # Examples deliberately choose extremes; they are explanations, not prevalence estimates.
    cases=pd.concat([
        d.loc[d.threshold_selected & d.redeemed_15d.eq(0)].nlargest(5,'selected_probability').assign(case_type='high_score_not_redeemed'),
        d.loc[~d.threshold_selected & d.redeemed_15d.eq(1)].nsmallest(5,'selected_probability').assign(case_type='low_score_redeemed')])
    case_cols=['case_type','row_id','user_id','merchant_id','date_received','distance','discount_raw','selected_probability','redeemed_15d','user_mature_history_receipts','user_mature_history_redemption_rate','merchant_mature_history_receipts','merchant_mature_history_redemption_rate']
    cases[case_cols].to_csv(TABLES/'final_test_error_cases_v1.csv',index=False)
    dedup=d.loc[~d.is_exact_duplicate].copy()
    sensitivity={'policy':'remove_current_exact_duplicate_extra_rows_only','records':len(dedup),
        'average_precision':float(average_precision_score(dedup.redeemed_15d,dedup.selected_probability)),
        'base_rate':float(dedup.redeemed_15d.mean()),
        'threshold_precision':float(dedup.loc[dedup.threshold_selected,'redeemed_15d'].mean()),
        'note':'模型、历史、概率不重算，只移除当前重复样本；未对去重后总体重新选每日top10'}
    pd.DataFrame([sensitivity]).to_csv(TABLES/'final_test_duplicate_sensitivity_v1.csv',index=False)
    # Store local predictions for SQL audit. No deletes or replacing existing data.
    pred=d[['row_id','user_id','merchant_id','date_received','redeemed_15d']].copy()
    for name,col in [('constant','constant_probability'),('logistic_static','static_probability'),('logistic_history','history_probability')]:pred[col]=scores[name]
    pred['history_threshold_selected']=threshold_masks['logistic_history']
    pred['history_daily_top10_selected']=top_masks['logistic_history']
    pred['seen_training_user']=d.seen_training_user
    pred.to_csv(ROOT/'data/processed/test_predictions_v1.csv',index=False,date_format='%Y-%m-%d')
    execute((ROOT/'sql/09_final_test.sql').read_text(encoding='utf-8'))
    before=int(query('SELECT COUNT(*) AS n FROM tianchi_coupon.test_predictions_v1').n.iloc[0])
    assert before==0,'Existing test predictions: refuse append/overwrite.'
    execute("BEGIN;\n\\copy tianchi_coupon.test_predictions_v1 FROM 'data/processed/test_predictions_v1.csv' WITH (FORMAT CSV,HEADER TRUE)\nCOMMIT;")
    sql_check=query('''SELECT COUNT(*) AS records,SUM(redeemed_15d) AS positive,
       COUNT(*) FILTER(WHERE history_threshold_selected) AS threshold_selected,
       SUM(redeemed_15d) FILTER(WHERE history_threshold_selected) AS threshold_tp,
       COUNT(*) FILTER(WHERE history_daily_top10_selected) AS top10_selected,
       SUM(redeemed_15d) FILTER(WHERE history_daily_top10_selected) AS top10_tp
       FROM tianchi_coupon.test_predictions_v1''').iloc[0]
    chosen=metrics.set_index('model').loc[selected_name]
    expected={'records':len(d),'positive':int(y.sum()),'threshold_selected':chosen.fixed_threshold_selected,
              'threshold_tp':chosen.fixed_threshold_tp,'top10_selected':chosen.daily_top10_selected,'top10_tp':chosen.daily_top10_tp}
    for key,value in expected.items():assert int(sql_check[key])==int(value),key
    daily_history=pd.DataFrame(daily).loc[lambda z:z.model.eq(selected_name)]
    threshold_daily=daily_history.loc[daily_history.policy.eq('fixed_threshold')]
    top_daily=daily_history.loc[daily_history.policy.eq('daily_top10')]
    val=pd.read_csv(TABLES/'validation_model_comparison_v1.csv').set_index('model').loc[selected_name]
    figs=ROOT/'reports/figures';figs.mkdir(exist_ok=True)
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4.3))
    ax1.plot(pd.to_datetime(threshold_daily.date),threshold_daily.hit_rate*100,'o-',label='Frozen threshold')
    ax1.plot(pd.to_datetime(top_daily.date),top_daily.hit_rate*100,'o-',label='Daily top 10%')
    ax1.axhline(10,color='gray',ls='--',alpha=.6);ax1.set(title='June selection rate',ylabel='Selected records (%)');ax1.legend();ax1.tick_params(axis='x',rotation=45)
    ax2.plot(calibration.mean_probability,calibration.observed_redemption_rate,'o-',label='Frozen history model')
    ax2.plot([0,1],[0,1],'--',color='gray');ax2.set(title='June probability calibration',xlabel='Mean predicted probability',ylabel='Observed redemption rate',xlim=(0,1),ylim=(0,1));ax2.legend()
    fig.tight_layout();fig.savefig(figs/'final_test_stability_v1.png',dpi=160);plt.close(fig)
    summary_rows=[]
    for r in metrics.itertuples():summary_rows.append(f'| {r.model} | {r.average_precision:.4f} | {r.roc_auc:.4f} | {r.daily_top10_precision:.2%} | {r.daily_top10_recall:.2%} | {r.fixed_threshold_hit_rate:.2%} | {r.fixed_threshold_precision:.2%} |' if pd.notna(r.fixed_threshold_precision) else f'| {r.model} | {r.average_precision:.4f} | {r.roc_auc:.4f} | {r.daily_top10_precision:.2%} | {r.daily_top10_recall:.2%} | {r.fixed_threshold_hit_rate:.2%} | 不可计算 |')
    group_rows=[]
    for r in pd.DataFrame(subgroup).itertuples():
        if r.group in ['seen_training_user','unseen_training_user','unseen_training_merchant']:
            group_rows.append(f'| {r.group} | {r.records:,} | {r.base_rate:.2%} | {r.average_precision:.4f} |')
    error_rows=[]
    for r in cases[case_cols].head(2).itertuples():error_rows.append(f'| {r.row_id} | {r.case_type} | {r.selected_probability:.2%} | {r.redeemed_15d} |')
    for r in cases[case_cols].tail(2).itertuples():error_rows.append(f'| {r.row_id} | {r.case_type} | {r.selected_probability:.2%} | {r.redeemed_15d} |')
    report=f'''# 第四阶段：冻结模型六月时间外测试

## 结果与验证方式

对2016-06-01至06-15的{len(d):,}条成熟领券记录首次评分，15天核销{int(y.sum()):,}条，基准核销率{y.mean():.2%}。评估前核对原始数据、特征SQL、训练代码和两个模型文件的冻结哈希；没有重新训练、校准或选择阈值。预测导入PostgreSQL后，整体计数、命中数与命中核销数均与Python一致。

| 模型 | AP | ROC-AUC | 每日前10%核销率 | 核销覆盖Recall | 固定阈值命中率 | 固定阈值核销率 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary_rows)}

constant预测训练基准概率，前10%同分按既定无标签哈希排序；其固定阈值在验证集选为不命中任何记录，测试也保持该方案，不临时调整。

## 验证到测试的变化

选定history模型AP由验证{val.average_precision:.4f}变为测试{chosen.average_precision:.4f}；每日前10%核销率由{val.daily_top10_precision:.2%}变为{chosen.daily_top10_precision:.2%}。没有据此重选static/history或更改输入。两个Logistic的测试结果仅用于报告，不用来重新选赢家。

固定阈值{frozen['threshold']:.6f}从验证约10%命中变为测试{chosen.fixed_threshold_hit_rate:.2%}，每日命中率范围{threshold_daily.hit_rate.min():.2%}至{threshold_daily.hit_rate.max():.2%}。固定概率阈值不保证容量；每日前10%选择{int(chosen.daily_top10_selected):,}条记录、{int(chosen.daily_top10_selected_users):,}个去重用户。日末排序需要当日完整候选集合，不能声称已实现即时线上容量控制。

## 用户与商户分群

| 分群 | 记录数 | 核销基准率 | AP |
|---|---:|---:|---:|
{chr(10).join(group_rows)}

已见指曾在训练领取样本中出现，未见不等于新注册，且可能在等待期出现历史。同一用户多笔记录、同商户及重复行相关，分群AP受基准率影响，不能直接把不同群AP差解释为歧视或显著性。完整分群与容量指标见final_test_groups_v1.csv。

## 误判案例

| row_id | 类型 | 冻结模型概率 | 是否15天核销 |
|---|---|---:|---:|
{chr(10).join(error_rows)}

完整10例包含当前券、距离和成熟历史，见final_test_error_cases_v1.csv。高分未核销可能与当前需求、券限制或不可见场景有关；低分核销可能来自缺失历史或偶发需求，但数据不能确认个体真实原因。案例刻意选择极端分数，不能当作总体占比；未核销也不是欺诈或违规。

## 校准与重复敏感性

模型平均预测概率{chosen.mean_probability:.2%}，实际核销率{y.mean():.2%}，Brier={chosen.brier_score:.4f}。按固定概率区间观察校准，已展示各区间样本量；不在测试数据拟合校准器。若后续要校准，另建版本并取得新的时间外数据。

仅剔除当前完全重复的额外行、维持历史和模型不变后，样本{len(dedup):,}条、AP={sensitivity['average_precision']:.4f}。这不替代全历史去重重训实验，且没有对去重后样本再调阈值或重选日排序。

![六月容量与校准](figures/final_test_stability_v1.png)

## 项目可支持的结论

可以报告冻结核销模型在这段时间的预测排序能力，以及约束下的核销覆盖；不能报告触达增量、券套利识别率、挽回金额或上线成果。前两轮曾看过全期间描述性概览，因此六月不是完全未经任何观察的数据；本次仍是冻结后首次模型评估，已有概览的限制应披露。

六月现在已经使用，不再作为后续调参的未见测试集。下一步整理实验/监控方案、完整项目报告、复现入口和项目讲述。若继续改模型，使用新版本并寻求新的时间外窗口，当前六月只作已知回顾数据。

## 复现与审计

冻结配置保持原始快照，不篡改其当时“测试未使用”的记录；实际测试状态单独保存reports/test_run_v1.json。src/evaluate_final_test.py只加载模型，不调用fit；完成后再次运行会返回已有状态。首次评分后，报告因PostgreSQL布尔文本解析问题中断，修复后从缓存继续，没有重新查询六月原始标签；history概率沿用缓存，static概率仅为导入从缓存特征和同一冻结模型重建，全部模型指标与首轮保存结果一致。修复不改变模型、阈值或选择策略。预测与分群表保存于reports/tables/final_test_*.csv，DBeaver可查询tianchi_coupon.test_predictions_v1，参考sql/09_final_test.sql。
'''
    (ROOT/'reports/04_final_test_report.md').write_text(report,encoding='utf-8')
    # Confirm the test did not mutate frozen sources or model weights.
    assert hashlib.sha256(frozen_path.read_bytes()).hexdigest()==state['frozen_config_sha256']
    for name,expected_hash in frozen['models_sha256'].items():assert hashlib.sha256((ROOT/f'models/{name}_v1.joblib').read_bytes()).hexdigest()==expected_hash
    state.update(status='completed',completed_at_utc=datetime.now(timezone.utc).isoformat(),records=len(d),positive=int(y.sum()),sql_python_checks='all matched',final_test_now_used=True,
                 prediction_sha256=hashlib.sha256((ROOT/'data/processed/test_predictions_v1.csv').read_bytes()).hexdigest())
    state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    print(metrics[['model','average_precision','roc_auc','daily_top10_precision','daily_top10_recall','fixed_threshold_hit_rate','fixed_threshold_precision']].to_string(index=False))
    print('Final test completed; frozen models and thresholds unchanged.')


if __name__=='__main__':main()
