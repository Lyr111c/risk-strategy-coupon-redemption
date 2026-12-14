"""Read-only checks of stored evidence; no fitting, rescoring or database writes.
Writes an audit result and explicitly hypothetical experiment sample sizes.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss

ROOT=Path(__file__).resolve().parents[1]


def main():
    frozen=json.loads((ROOT/'config/frozen_baseline_v1.json').read_text(encoding='utf-8'))
    state=json.loads((ROOT/'reports/test_run_v1.json').read_text(encoding='utf-8'))
    cfg=json.loads((ROOT/'config/project.json').read_text(encoding='utf-8'))
    checks=[]
    paths=[(ROOT/cfg['raw_file'],frozen['raw_sha256']),
        (ROOT/'sql/07_full_history_features.sql',frozen['feature_sql_sha256']),
        (ROOT/'src/train_baseline.py',frozen['training_script_sha256']),
        (ROOT/'config/frozen_baseline_v1.json',state['frozen_config_sha256']),
        (ROOT/'data/processed/test_predictions_v1.csv',state['prediction_sha256'])]
    paths.extend((ROOT/f'models/{name}_v1.joblib',expected) for name,expected in frozen['models_sha256'].items())
    for path,expected in paths:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,path.name
    checks.append('Raw, feature SQL, training code, frozen config, both models and test predictions hashes match.')
    table=pd.read_csv(ROOT/'reports/tables/final_test_model_comparison_v1.csv',float_precision='round_trip').set_index('model')
    pred=pd.read_csv(ROOT/'data/processed/test_predictions_v1.csv',float_precision='round_trip')
    scored=pd.read_csv(ROOT/'data/processed/final_test_scored_v1.csv',float_precision='round_trip')
    assert state['status']=='completed' and state['model_refit'] is False and state['threshold_reselected'] is False
    assert pred.row_id.nunique()==len(pred)==state['records']
    assert pred.redeemed_15d.sum()==state['positive']
    np.testing.assert_array_equal(pred.row_id,scored.row_id)
    for name,col in [('constant','constant_probability'),('logistic_static','static_probability'),('logistic_history','history_probability')]:
        yy=pred.redeemed_15d.to_numpy();ss=pred[col].to_numpy()
        actual=[average_precision_score(yy,ss),roc_auc_score(yy,ss),brier_score_loss(yy,ss)]
        expected=table.loc[name,['average_precision','roc_auc','brier_score']].to_numpy(dtype=float)
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
    for prefix,col in [('fixed_threshold','history_threshold_selected'),('daily_top10','history_daily_top10_selected')]:
        mask=pred[col].to_numpy(dtype=bool)
        actual=[mask.sum(),pred.loc[mask,'redeemed_15d'].sum(),pred.loc[mask,'user_id'].nunique()]
        expected=table.loc['logistic_history',[f'{prefix}_selected',f'{prefix}_tp',f'{prefix}_selected_users']].to_numpy(dtype=int)
        np.testing.assert_array_equal(actual,expected)
    checks.append('Saved scores independently reproduce AP, ROC-AUC, Brier, selected counts, positives and users.')
    reproduction=json.loads((ROOT/'reports/reproduction_verification.json').read_text(encoding='utf-8'))
    assert reproduction['status']=='passed' and reproduction['original_frozen_files_modified'] is False
    checks.append('Isolated fresh-database rebuild passed all four result-table comparisons.')
    for filename in ['reports/final_report.md','reports/experiment_and_monitoring.md','notes/project_interview_and_resume.md','docs/reproduction_guide.md']:
        assert (ROOT/filename).is_file(),filename
    checks.append('Final report, experiment plan, interview/resume material and reproduction guide exist.')
    assumptions=[]
    for p1 in [.075,.08]:
        p0=.07;alpha=.05;power=.8;pbar=(p0+p1)/2
        n=math.ceil(((norm.ppf(1-alpha/2)*math.sqrt(2*pbar*(1-pbar))+
                     norm.ppf(power)*math.sqrt(p0*(1-p0)+p1*(1-p1)))**2)/(p1-p0)**2)
        assumptions.append({'p0_assumed':p0,'p1_assumed':p1,'mde_percentage_points':100*(p1-p0),
            'alpha_two_sided':alpha,'power':power,'users_per_arm_approx':n,'total_users_approx':2*n,
            'source':'hypothetical user-level assigned-cohort planning example, NOT an observed reminder effect or record-level June rate',
            'formula':'unpooled alternative variance plus pooled null variance normal approximation'})
    (ROOT/'reports/experiment_sample_size.json').write_text(json.dumps(assumptions,ensure_ascii=False,indent=2),encoding='utf-8')
    result={'status':'passed','checked_at_utc':datetime.now(timezone.utc).isoformat(),'checks':checks,
        'training_repeated':False,'final_test_queried_again':False,
        'user_independent_mastery_verified':False,
        'experiment_or_deployment_executed':False}
    (ROOT/'reports/project_acceptance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2));print('Hypothetical sample sizes:',[(r['mde_percentage_points'],r['users_per_arm_approx']) for r in assumptions])


if __name__=='__main__':main()
