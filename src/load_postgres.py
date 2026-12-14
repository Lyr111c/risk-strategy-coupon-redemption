"""Use psql and caller-provided PGPASSWORD/pgpass; never save credentials.
Local defaults match existing DBeaver localhost PostgreSQL connection.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--psql', default=r'C:\Program Files\PostgreSQL\18\bin\psql.exe')
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', default='5432')
    parser.add_argument('--database', default='postgres')
    parser.add_argument('--user', default='postgres')
    a = parser.parse_args()
    base = [a.psql, '-X', '-w', '-v', 'ON_ERROR_STOP=1', '-h', a.host, '-p', a.port, '-U', a.user, '-d', a.database]

    def run(sql, tuples=False):
        opts = ['-A', '-t'] if tuples else []
        # UTF8 on stdin/stdout irrespective of Windows console encoding.
        result = subprocess.run(base + opts, input=sql, capture_output=True, text=True, encoding='utf-8', cwd=ROOT, env={**os.environ, 'PGCLIENTENCODING': 'UTF8'})
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        return result.stdout.strip()

    profile_path = ROOT / 'reports/data_profile.json'
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    cfg = json.loads((ROOT / 'config/project.json').read_text(encoding='utf-8'))
    if hashlib.sha256((ROOT / cfg['raw_file']).read_bytes()).hexdigest() != profile['sha256']:
        raise RuntimeError('Raw file changed after preparation; regenerate prepared data first.')
    run((ROOT / 'sql/01_create_raw.sql').read_text(encoding='utf-8'))
    count = int(run('SELECT COUNT(*) FROM tianchi_coupon.offline_raw;', True))
    # Relative ASCII paths avoid Windows psql client filename codepage issues.
    raw_path = Path(cfg['raw_file']).as_posix().replace("'", "''")
    if count == 0:
        print('Importing raw CSV...', flush=True)
        cols = 'user_id_text,merchant_id_text,coupon_id_text,discount_rate_text,distance_text,date_received_text,date_consumed_text'
        run(f"BEGIN;\n\\copy tianchi_coupon.offline_raw({cols}) FROM '{raw_path}' WITH (FORMAT csv, HEADER true, ENCODING 'UTF8')\nCOMMIT;")
    elif count != profile['raw_rows']:
        raise RuntimeError('Existing raw table has a different row count; refusing append or overwrite.')
    # Verify source columns line-by-line using row_id ordering, not just row count.
    print('Verifying raw CSV content and materializing clean data...', flush=True)
    from io import StringIO
    raw_sql = 'SELECT user_id_text,merchant_id_text,coupon_id_text,discount_rate_text,distance_text,date_received_text,date_consumed_text FROM tianchi_coupon.offline_raw ORDER BY row_id'
    text = run(f'COPY ({raw_sql}) TO STDOUT WITH (FORMAT CSV, HEADER FALSE);')
    exported = pd.read_csv(StringIO(text), header=None, dtype='string', keep_default_na=False)
    source = pd.read_csv(ROOT / cfg['raw_file'], dtype='string', keep_default_na=False)
    if not exported.equals(source.set_axis(range(7), axis=1)):
        raise RuntimeError('Database raw content differs from source; refusing to reuse.')
    del text, exported, source
    run((ROOT / 'sql/02_clean_and_index.sql').read_text(encoding='utf-8'))
    run('CREATE TABLE IF NOT EXISTS tianchi_coupon.feature_sample_ids(row_id bigint PRIMARY KEY REFERENCES tianchi_coupon.offline_raw(row_id));')
    samples = int(run('SELECT COUNT(*) FROM tianchi_coupon.feature_sample_ids;', True))
    ids_path = 'data/processed/feature_sample_ids.csv'
    if samples == 0:
        run(f"BEGIN;\n\\copy tianchi_coupon.feature_sample_ids(row_id) FROM '{ids_path}' WITH (FORMAT csv, HEADER true)\nCOMMIT;")
    ids = pd.read_csv(ROOT / 'data/processed/feature_sample_ids.csv').row_id.sort_values().tolist()
    saved_ids = [int(x) for x in run('SELECT row_id FROM tianchi_coupon.feature_sample_ids ORDER BY row_id;', True).splitlines()]
    if ids != saved_ids:
        raise RuntimeError('Existing sample IDs differ; refusing overwrite.')
    run((ROOT / 'sql/05_history_features.sql').read_text(encoding='utf-8'))
    metric_sql = '''SELECT COUNT(*) AS raw_rows,COUNT(DISTINCT user_id) AS unique_users,
        COUNT(DISTINCT merchant_id) AS unique_merchants,
        COUNT(*) FILTER(WHERE has_coupon_receipt) AS coupon_receipts,
        COUNT(*) FILTER(WHERE label_mature) AS mature_receipts,
        SUM(redeemed_15d) AS redeemed_15d,
        COUNT(*) FILTER(WHERE is_exact_duplicate) AS extra_exact_duplicates
        FROM tianchi_coupon.offline_clean'''
    sql_profile = pd.read_csv(StringIO(run(f'COPY ({metric_sql}) TO STDOUT WITH (FORMAT CSV, HEADER TRUE);')))
    for key in sql_profile.columns:
        assert int(sql_profile[key].iloc[0]) == profile[key], f'Metric mismatch: {key}'
    sql_features = pd.read_csv(StringIO(run('COPY (SELECT * FROM tianchi_coupon.features_sample ORDER BY row_id) TO STDOUT WITH (FORMAT CSV, HEADER TRUE);')))
    python_features = pd.read_csv(ROOT / 'data/processed/features_sample.csv').sort_values('row_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(sql_features, python_features, check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-12)
    sql_features.to_csv(ROOT / 'reports/tables/sql_features_verified.csv', index=False)
    # Compare group-level tables as well; their arithmetic is independent in SQL.
    comparisons = {
        'monthly_redemption.csv': "SELECT to_char(date_received,'YYYY-MM') AS receipt_month,COUNT(*) AS receipts,SUM(redeemed_15d) AS redeemed_15d,COUNT(DISTINCT user_id) AS users,AVG(redeemed_15d::numeric) AS redemption_rate_15d FROM tianchi_coupon.offline_clean WHERE label_mature GROUP BY 1 ORDER BY 1",
        'discount_redemption.csv': 'SELECT discount_type,COUNT(*) AS receipts,SUM(redeemed_15d) AS redeemed_15d,COUNT(DISTINCT user_id) AS users,AVG(redeemed_15d::numeric) AS redemption_rate_15d FROM tianchi_coupon.offline_clean WHERE label_mature GROUP BY 1 ORDER BY 1',
    }
    for filename, query in comparisons.items():
        db = pd.read_csv(StringIO(run(f'COPY ({query}) TO STDOUT WITH (FORMAT CSV, HEADER TRUE);')))
        py = pd.read_csv(ROOT / 'reports/tables' / filename).sort_values(db.columns[0]).reset_index(drop=True)
        pd.testing.assert_frame_equal(db, py, check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-12)
    profile['postgresql_import_status'] = 'completed_and_verified'
    profile['database'] = {'host': a.host, 'port': a.port, 'database': a.database, 'schema': 'tianchi_coupon'}
    profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding='utf-8')
    report = ROOT / 'reports/01_initial_report.md'
    content = report.read_text(encoding='utf-8')
    content = content.replace('数据库导入尚未完成：PostgreSQL 运行中，但命令行需要认证，DBeaver 窗口控制失败。sql/ 中已提供建表、清洗视图、分析和特征查询；认证完成后核对 SQL 与 Python 结果。',
        '数据库导入已完成：使用本机 PostgreSQL，建立 tianchi_coupon schema。原始数据逐行字段比对一致，核心计数及月度/折扣分组与 Python 一致，1000 行历史特征全部逐列核对通过。DBeaver 已打开，但界面控制失败，导入通过 psql 完成。')
    content = content.replace('下一步：完成 PostgreSQL 导入与核对，独立重写 3 道基础 SQL，再检查用户/商户分层核销差异。', '下一步：独立重写 3 道基础 SQL，再检查用户/商户分层核销差异。')
    report.write_text(content, encoding='utf-8')
    print('Verified raw contents, summary metrics, grouped metrics and 1000 point-in-time feature rows.')


if __name__ == '__main__':
    main()
