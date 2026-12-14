"""Validate full point-in-time features and fit preplanned validation baselines.
Final June test labels are neither queried nor scored in this stage.
"""
from pathlib import Path
from io import StringIO
import argparse
import hashlib
import json
import os
import platform
import subprocess
import warnings
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,log_loss,precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
TABLES=ROOT/'reports/tables'
STATIC=['distance','distance_missing','discount_is_threshold','min_spend','reduction','pay_ratio','receipt_weekday']
COUNTS=[f'{e}_{f}' for e in ['user','merchant'] for f in ['claim_cnt_7d','claim_cnt_30d','consumption_cnt_30d','mature_history_receipts']]
HISTORY=[f'log1p_{c}' for c in COUNTS]+[f'{e}_{f}' for e in ['user','merchant'] for f in ['mature_history_redemption_rate','no_mature_history']]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--psql',default=r'C:\Program Files\PostgreSQL\18\bin\psql.exe')
    a=p.parse_args()
    plan=json.loads((ROOT/'config/model_plan.json').read_text(encoding='utf-8'))
    frozen_path=ROOT/'config/frozen_baseline_v1.json'
    if frozen_path.exists():
        raise RuntimeError('baseline_v1 is already frozen; use a new version for further development, do not overwrite.')
    cmd=[a.psql,'-X','-w','-v','ON_ERROR_STOP=1','-h','localhost','-p','5432','-d','postgres','-U','postgres']

    def query(sql):
        r=subprocess.run(cmd,input=f'COPY ({sql}) TO STDOUT WITH (FORMAT CSV,HEADER TRUE);',capture_output=True,text=True,encoding='utf-8',cwd=ROOT,env={**os.environ,'PGCLIENTENCODING':'UTF8'})
        if r.returncode: raise RuntimeError(r.stderr.strip())
        return pd.read_csv(StringIO(r.stdout.strip()))

    qa=query('''SELECT COUNT(*) AS feature_rows,COUNT(DISTINCT row_id) AS unique_rows,
       COUNT(*) FILTER(WHERE user_claim_cnt_7d>user_claim_cnt_30d OR merchant_claim_cnt_7d>merchant_claim_cnt_30d) AS invalid_windows
       FROM tianchi_coupon.features_full_v1''').iloc[0]
    profile=json.loads((ROOT/'reports/data_profile.json').read_text(encoding='utf-8'))
    cfg=json.loads((ROOT/'config/project.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((ROOT/cfg['raw_file']).read_bytes()).hexdigest()==profile['sha256']
    assert qa.feature_rows==qa.unique_rows==profile['coupon_receipts'] and qa.invalid_windows==0
    print('Exporting train/validation features only; June labels remain reserved...',flush=True)
    d=query('''SELECT f.*,c.redeemed_15d,c.label_ready_date,c.is_exact_duplicate
       FROM tianchi_coupon.features_full_v1 f JOIN tianchi_coupon.offline_clean c USING(row_id)
       WHERE (f.date_received BETWEEN DATE '2016-02-01' AND DATE '2016-03-31')
          OR (f.date_received BETWEEN DATE '2016-04-16' AND DATE '2016-05-15')
       ORDER BY f.row_id''')
    d['date_received']=pd.to_datetime(d.date_received)
    d['label_ready_date']=pd.to_datetime(d.label_ready_date)
    assert d.row_id.nunique()==len(d) and d.redeemed_15d.notna().all()
    assert d.date_received.max()<pd.Timestamp('2016-06-01')
    for c in COUNTS: d[f'log1p_{c}']=np.log1p(d[c])
    d.to_csv(ROOT/'data/processed/model_train_validation_v1.csv',index=False)
    train=d.loc[d.date_received.between(*plan['train_receipts'])].copy()
    val=d.loc[d.date_received.between(*plan['validation_receipts'])].copy()
    assert train.label_ready_date.lt(plan['train_as_of']).all()
    assert val.label_ready_date.lt(plan['validation_as_of']).all()
    assert set(train.row_id).isdisjoint(set(val.row_id))
    assert all(c not in STATIC+HISTORY for c in ['row_id','user_id','merchant_id','coupon_id','redeemed_15d','label_ready_date'])

    # Compare original independent Python feature sample, excluding June rows.
    old=pd.read_csv(ROOT/'data/processed/features_sample.csv')
    old['date_received']=pd.to_datetime(old.date_received)
    matched=d.merge(old,on='row_id',suffixes=('','_old'),validate='one_to_one')
    for f in ['claim_cnt_7d','claim_cnt_30d','mature_history_receipts','mature_history_redemption_rate']:
        np.testing.assert_allclose(matched[f'user_{f}'],matched[f],rtol=1e-12,atol=1e-12,equal_nan=True)
    np.testing.assert_allclose(matched.user_consumption_cnt_30d,matched.observed_consumption_cnt_30d)
    # Independent raw-row calculations verify user and merchant histories on 50 rows.
    clean=pd.read_csv(ROOT/'data/processed/tianchi_offline_clean.csv',usecols=['row_id','user_id','merchant_id','date_received','date_consumed','label_ready_date','has_coupon_receipt','redeemed_15d'],parse_dates=['date_received','date_consumed','label_ready_date'])
    sampled=d.sample(50,random_state=plan['random_seed']).sort_values('row_id')
    audit=[]
    for entity in ['user','merchant']:
        idcol=f'{entity}_id'
        histories={k:g for k,g in clean.loc[clean[idcol].isin(sampled[idcol])].groupby(idcol)}
        for r in sampled.itertuples():
            h=histories[getattr(r,idcol)]
            claims=h.loc[h.has_coupon_receipt & h.date_received.lt(r.date_received)]
            consumes=h.loc[h.date_consumed.lt(r.date_received)]
            mature=claims.loc[claims.label_ready_date.lt(r.date_received)]
            expected={
                'claim_cnt_7d':int(claims.date_received.ge(r.date_received-pd.Timedelta(days=7)).sum()),
                'claim_cnt_30d':int(claims.date_received.ge(r.date_received-pd.Timedelta(days=30)).sum()),
                'consumption_cnt_30d':int(consumes.date_consumed.ge(r.date_received-pd.Timedelta(days=30)).sum()),
                'mature_history_receipts':len(mature),
                'mature_history_redemption_rate':float(mature.redeemed_15d.mean()) if len(mature) else np.nan,
            }
            for feature,value in expected.items():
                actual=getattr(r,f'{entity}_{feature}')
                np.testing.assert_allclose(actual,value,rtol=1e-12,atol=1e-12,equal_nan=True)
                audit.append({'row_id':r.row_id,'date_received':str(r.date_received.date()),'entity':entity,'feature':feature,'raw_row_value':value,'sql_value':actual,'matches':True})
    pd.DataFrame(audit).to_csv(TABLES/'full_feature_checks_v1.csv',index=False)
    del clean,histories
    print(f'Feature checks passed: {len(matched)} old-sample rows and 500 raw-row comparisons. Fitting baselines...',flush=True)
    ytrain=train.redeemed_15d.to_numpy(dtype=int); yval=val.redeemed_15d.to_numpy(dtype=int)
    constant=float(ytrain.mean())
    predictions={'constant':np.full(len(val),constant)}
    models={}
    convergence={}
    for name,columns in [('logistic_static',STATIC),('logistic_history',STATIC+HISTORY)]:
        model=Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler()),('lr',LogisticRegression(C=plan['logistic_C'],max_iter=plan['max_iter'],solver='lbfgs',class_weight=plan['class_weight'],random_state=plan['random_seed']))])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            model.fit(train[columns],ytrain)
        bad=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)]
        if bad: raise RuntimeError(f'{name} failed convergence: {bad}')
        convergence[name]=int(model.named_steps['lr'].n_iter_[0])
        # Independently confirm fitted imputer/scaler statistics come only from training.
        imp=model.named_steps['imputer']
        np.testing.assert_allclose(imp.statistics_,train[columns].median().fillna(0),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(model.named_steps['scale'].mean_,imp.transform(train[columns]).mean(axis=0),rtol=1e-10,atol=1e-10)
        predictions[name]=model.predict_proba(val[columns])[:,1]
        models[name]=(model,columns)
    # Stable label-independent tie break. A constant model's top-k is a pseudo-random comparator.
    tie=pd.util.hash_pandas_object(val.row_id.astype('string')+'_'+str(plan['random_seed']),index=False).to_numpy()
    results=[]; daily_rows=[]; selected_masks={}; thresholds={}
    for name,scores in predictions.items():
        selected=np.zeros(len(val),dtype=bool)
        for day,idx in val.reset_index(drop=True).groupby('date_received').indices.items():
            k=int(np.floor(len(idx)*plan['ranking_budget_fraction']))
            ranked=idx[np.lexsort((tie[idx],-scores[idx]))]
            selected[ranked[:k]]=True
            positive=int(yval[idx].sum()); hit=int(yval[ranked[:k]].sum())
            daily_rows.append({'model':name,'date':str(day.date()),'records':len(idx),'selected':k,'selected_users':int(val.iloc[ranked[:k]].user_id.nunique()),'selected_positive':hit,'precision':hit/k if k else np.nan,'recall':hit/positive if positive else np.nan})
        selected_masks[name]=selected
        max_n=int(np.floor(len(val)*plan['threshold_budget_fraction']))
        levels,counts=np.unique(scores,return_counts=True)
        descending=levels[::-1]; cumulative=np.cumsum(counts[::-1])
        allowed=np.flatnonzero(cumulative<=max_n)
        threshold=float(descending[allowed[-1]]) if len(allowed) else float(np.nextafter(scores.max(),np.inf))
        thresholds[name]=threshold
        hit=scores>=threshold
        assert hit.sum()<=max_n
        tp=int(yval[selected].sum()); n=int(selected.sum())
        results.append({'model':name,'records':len(val),'base_rate':float(yval.mean()),
            'average_precision':float(average_precision_score(yval,scores)),
            'roc_auc':float(roc_auc_score(yval,scores)),
            'brier_score':float(brier_score_loss(yval,scores)),
            'log_loss':float(log_loss(yval,scores,labels=[0,1])),
            'daily_top10_selected':n,'daily_top10_precision':tp/n,
            'daily_top10_recall':tp/int(yval.sum()),'daily_top10_lift':(tp/n)/yval.mean(),
            'daily_top10_users':int(val.loc[selected,'user_id'].nunique()),
            'frozen_threshold':threshold,'threshold_hit_rate':float(hit.mean()),
            'threshold_precision':float(yval[hit].mean()) if hit.any() else None,
            'threshold_recall':float(yval[hit].sum()/yval.sum()),
            'iterations':convergence.get(name,0)})
    metrics=pd.DataFrame(results)
    metrics.to_csv(TABLES/'validation_model_comparison_v1.csv',index=False)
    pd.DataFrame(daily_rows).to_csv(TABLES/'validation_daily_ranking_v1.csv',index=False)
    selected_model=max(['logistic_static','logistic_history'],key=lambda n:float(metrics.set_index('model').loc[n,'average_precision']))
    # Do not select by final test. Snapshot records exactly which artifacts were frozen.
    (ROOT/'models').mkdir(exist_ok=True)
    coefficients=[]
    for name,(model,columns) in models.items():
        joblib.dump({'pipeline':model,'feature_columns':columns},ROOT/f'models/{name}_v1.joblib')
        coefficients.extend({'model':name,'feature':c,'standardized_coefficient':float(v)} for c,v in zip(columns,model.named_steps['lr'].coef_[0]))
    pd.DataFrame(coefficients).to_csv(TABLES/'model_coefficients_v1.csv',index=False)
    scored=val[['row_id','user_id','date_received','redeemed_15d']].copy()
    for name,values in predictions.items(): scored[name]=values
    scored.to_csv(ROOT/'data/processed/validation_predictions_v1.csv',index=False)
    split_table=[]
    for name,frame in [('train',train),('validation',val)]:
        split_table.append({'split':name,'records':len(frame),'users':int(frame.user_id.nunique()),'positive':int(frame.redeemed_15d.sum()),'base_rate':float(frame.redeemed_15d.mean()),'first_receipt':str(frame.date_received.min().date()),'last_receipt':str(frame.date_received.max().date()),'latest_label_ready':str(frame.label_ready_date.max().date())})
    pd.DataFrame(split_table).to_csv(TABLES/'model_split_summary_v1.csv',index=False)
    subgroup=[]
    for group,mask in [('seen_training_user',val.user_id.isin(train.user_id)),('unseen_training_user',~val.user_id.isin(train.user_id))]:
        yy=yval[mask];ss=predictions[selected_model][mask]
        if mask.sum():
            subgroup.append({'group':group,'records':int(mask.sum()),'base_rate':float(yy.mean()),'average_precision':float(average_precision_score(yy,ss)),'roc_auc':float(roc_auc_score(yy,ss)) if len(np.unique(yy))==2 else None})
    pd.DataFrame(subgroup).to_csv(TABLES/'validation_user_groups_v1.csv',index=False)
    figures=ROOT/'reports/figures';figures.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(7.5,4.7))
    for name,scores in predictions.items():
        if name=='constant': continue
        prec,rec,_=precision_recall_curve(yval,scores)
        ax.plot(rec,prec,label=f'{name} (AP={average_precision_score(yval,scores):.3f})')
    ax.axhline(yval.mean(),color='gray',ls='--',label=f'Validation base rate {yval.mean():.3f}')
    ax.set(xlabel='Recall',ylabel='Precision',title='Validation precision-recall; June test reserved',xlim=(0,1),ylim=(0,1));ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figures/'validation_pr_curve_v1.png',dpi=160);plt.close(fig)
    frozen={'plan':plan,'selected_model':selected_model,'threshold':thresholds[selected_model],
        'constant_probability':constant,'feature_columns':models[selected_model][1],
        'raw_sha256':profile['sha256'],'feature_sql_sha256':hashlib.sha256((ROOT/'sql/07_full_history_features.sql').read_bytes()).hexdigest(),
        'training_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'models_sha256':{name:hashlib.sha256((ROOT/f'models/{name}_v1.joblib').read_bytes()).hexdigest() for name in models},
        'test_status':'not_queried_or_scored','feature_rows':int(qa.feature_rows),
        'feature_checks':{'previous_sample_rows':len(matched),'independent_raw_comparisons':len(audit)},
        'environment':{'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'matplotlib':matplotlib.__version__,'joblib':joblib.__version__}}
    rows=[]
    for r in metrics.itertuples():
        rows.append(f'| {r.model} | {r.average_precision:.4f} | {r.roc_auc:.4f} | {r.brier_score:.4f} | {r.daily_top10_precision:.2%} | {r.daily_top10_recall:.2%} | {r.daily_top10_lift:.2f} |')
    chosen=metrics.set_index('model').loc[selected_model]
    report=f'''# 第三阶段：全量历史特征与验证集模型基线

## 本阶段结果

全量领券特征共{int(qa.feature_rows):,}行，row_id唯一，无7天计数大于30天计数的异常。与上一阶段独立Python样本核对{len(matched)}行，另从原始清洗记录核对50个当前样本的用户/商户各5项历史指标，共500项均一致。

训练集{len(train):,}条领券，核销率{ytrain.mean():.2%}；验证集{len(val):,}条，核销率{yval.mean():.2%}。训练领取日期02-01至03-31，验证04-16至05-15，标签分别在04-16/06-01开始前成熟。六月测试尚未查询标签或评估。特征窗口可含间隔期历史行为。

## 验证集比较

| 模型 | Average precision | ROC-AUC | Brier（越低越好） | 每日前10%核销率 | 核销覆盖Recall | 相对当期基准Lift |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Average precision使用sklearn的非插值AP，不写作梯形PR-AUC。Brier衡量概率误差；更高的排序能力不保证概率校准可靠。constant始终预测训练核销率；其每天前10%按无标签稳定哈希打破平分，因此是一份可复现随机排序对照，不是更聪明的常数排序。

每天按floor(当日记录数×10%)取最高分，比较审核/触达容量相同的离线记录排序；少量向下取整使整体略低于10%。这是模拟容量假设，不是实际触达动作，也不是风险识别。以记录为单位，同用户可能多次入选，未评估真实用户打扰成本。

## 输入与泄漏检查

static使用距离及缺失标志、折扣类型、门槛/减免、门槛处实付比例、领取星期。history追加用户和商户7/30天领券、30天已观察消费、成熟历史计数及核销率。计数采用log1p。没有输入row_id、用户/商户/券编号或当前结果；ID只用于关联。

SQL以实体每日时间轴计算RANGE窗口[t-7天,t)、[t-30天,t)，不使用ROWS冒充日期；消费按已发生日期进入。成熟历史在领取日期+16日开始加入，确保领取日+15日严格早于当前日。标签本身在特征表之外关联。

缺失以训练中位数填充，缺少历史单独标记，标准化与Logistic只在训练集拟合；已独立核对拟合统计量。两种Logistic固定C=1、无类别权重，均收敛；不做大规模调参。模型系数仅表达条件关联，不解释因果。weekday暂当数值输入是基线简化，后续版本可改分类编码，但不能根据六月结果决定。

## 冻结方案与阈值

按预定验证AP选择{selected_model}，模型与输入已保存，配置见config/frozen_baseline_v1.json。固定分数阈值{thresholds[selected_model]:.6f}在本次验证整体命中率{chosen.threshold_hit_rate:.2%}，命中核销率{chosen.threshold_precision:.2%}。阈值由验证分数分布选取，包含同分整个集合而不拆开；预算假设为总体不超过10%。

固定阈值不能保证未来或每日命中率仍为10%；每日Top10%排序与固定阈值是两个独立方案。最终测试需同时报告二者，若做在线即时决策还需设计实时容量控制；本项目日末排序假设不声称线上可实时实现。

## 局限与下一步

用户在训练/验证间重复出现，验证已分别报告训练已见/未见用户（后者不等于新注册用户），表为validation_user_groups_v1.csv。重复行保留，未做去重全历史模型敏感性；数据只精确到日期。训练与验证基准率不同，应检查校准与分布漂移。没有提供将领券当独立样本的显著性结论。

下一步使用冻结文件进行一次六月时间外测试，报告固定阈值和每日容量排序、用户分组、日度稳定性，以及误判例子。后续若修改模型，另建版本，不能把已经查看的六月继续当作未使用测试集。

![验证集PR曲线](figures/validation_pr_curve_v1.png)

## 复现

项目.venv内有依赖，认证仍通过进程环境/pgpass，不保存密码。先运行sql/07_full_history_features.sql，再运行 `.venv/Scripts/python.exe src/train_baseline.py`。baseline_v1冻结后脚本拒绝覆盖；新实验应建立新版本。模型文件在models/，表格在reports/tables/。依赖版本写入requirements.txt及冻结配置。

技术口径参考：[Average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)、[防止数据泄漏](https://scikit-learn.org/stable/common_pitfalls.html)。
'''
    (ROOT/'reports/03_baseline_report.md').write_text(report,encoding='utf-8')
    frozen_path.write_text(json.dumps(frozen,ensure_ascii=False,indent=2),encoding='utf-8')
    print(metrics.to_string(index=False));print('Frozen:',selected_model,'; final June test remains reserved.')


if __name__=='__main__': main()
