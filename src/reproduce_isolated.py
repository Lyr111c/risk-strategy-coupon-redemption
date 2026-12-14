"""Rebuild the complete pipeline in a new database and an isolated workspace.
Original frozen files and tables are never overwritten. Authentication is inherited.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--database',default='tianchi_replay_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--psql',default=r'C:\Program Files\PostgreSQL\18\bin\psql.exe')
    args=parser.parse_args()
    if not re.fullmatch(r'tianchi_replay_[a-z0-9_]+',args.database):
        raise ValueError('Database name must use the isolated tianchi_replay_ prefix and lowercase letters/digits/underscores.')
    work=ROOT/'replay_runs'/args.database
    if work.exists():raise RuntimeError('Replay directory already exists; use a new name, refusing overwrite.')
    env={**os.environ,'PGCLIENTENCODING':'UTF8','MPLCONFIGDIR':str(work/'.cache/matplotlib')}
    base=[args.psql,'-X','-w','-v','ON_ERROR_STOP=1','-h','localhost','-p','5432','-U','postgres']
    # A fresh database is intentional; no DROP, TRUNCATE or overwrite operations.
    result=subprocess.run(base+['-d','postgres'],input=f'CREATE DATABASE {args.database};',capture_output=True,text=True,encoding='utf-8',env=env)
    if result.returncode:raise RuntimeError(result.stderr.strip())
    for folder in ['src','sql','config','reports/tables','data/external/tianchi']:(work/folder).mkdir(parents=True,exist_ok=True)
    for path in (ROOT/'src').glob('*.py'):shutil.copy2(path,work/'src'/path.name)
    for path in (ROOT/'sql').glob('*.sql'):shutil.copy2(path,work/'sql'/path.name)
    for filename in ['project.json','model_plan.json']:shutil.copy2(ROOT/'config'/filename,work/'config'/filename)
    config=json.loads((work/'config/project.json').read_text(encoding='utf-8'))
    shutil.copy2(ROOT/config['raw_file'],work/config['raw_file'])
    # The frozen training/evaluation entrypoints predate connection parametrization.
    # Only their COPIES change the explicit database literal, and record their own hashes.
    for filename in ['train_baseline.py','evaluate_final_test.py']:
        path=work/'src'/filename
        source=path.read_text(encoding='utf-8')
        old="'-d','postgres'"
        if source.count(old)!=1:raise RuntimeError(f'Expected one database literal in {filename}')
        source=source.replace(old,f"'-d','{args.database}'")
        path.write_text(source,encoding='utf-8')
    logs=work/'reports/replay.log'

    def run_stage(label,command=None,sql=None):
        print(f'Start: {label}',flush=True)
        if command:
            result=subprocess.run([sys.executable]+command,cwd=work,capture_output=True,text=True,encoding='utf-8',env=env)
        else:
            result=subprocess.run(base+['-d',args.database],input=sql,cwd=work,capture_output=True,text=True,encoding='utf-8',env=env)
        with logs.open('a',encoding='utf-8') as f:f.write(f'\n=== {label} ===\n{result.stdout}\n{result.stderr}\n')
        if result.returncode:raise RuntimeError(f'{label} failed. See {logs}')
        print(f'Passed: {label}',flush=True)

    run_stage('raw preparation',['src/prepare_tianchi.py'])
    run_stage('fresh database import and reconciliation',['src/load_postgres.py','--database',args.database])
    run_stage('development segmentation',['src/analyze_segments.py','--database',args.database])
    run_stage('full history SQL',sql=(work/'sql/07_full_history_features.sql').read_text(encoding='utf-8'))
    run_stage('train and freeze',['src/train_baseline.py'])
    run_stage('frozen final-test replay',['src/evaluate_final_test.py'])
    compared=[]
    for filename in ['validation_model_comparison_v1.csv','final_test_model_comparison_v1.csv','model_split_summary_v1.csv','dev_user_redemption_summary.csv']:
        original=pd.read_csv(ROOT/'reports/tables'/filename,float_precision='round_trip')
        replay=pd.read_csv(work/'reports/tables'/filename,float_precision='round_trip')
        pd.testing.assert_frame_equal(original,replay,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-12)
        compared.append(filename)
    verification={'status':'passed','database':args.database,'workspace':str(work),'compared_tables':compared,
        'raw_preparation_rebuilt':True,'fresh_database_import':True,'training_rebuilt':True,
        'interpretation':'Numerical reproducibility only; replay of already-used June does not create a new independent evaluation.',
        'original_frozen_files_modified':False,'replica_database_literal_only_patch':True,
        'completed_at_utc':datetime.now(timezone.utc).isoformat()}
    (ROOT/'reports/reproduction_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(verification,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
