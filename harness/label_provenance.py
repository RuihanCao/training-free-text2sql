"""Arcwise label provenance: execute the corrected SQL, the SQL it replaced (the release's
own original_SQL, else SQL) and the dev_20240627 dev.json SQL on the original BIRD dev DBs,
and count result differences and wording differences. Writes WORK/aw_prov.json (used by
arcwise_strata.py)."""
import collections
import json
import os
import sqlite3
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
dev={str(d['question_id']):d for d in json.load(open(data.DEV_JSON))}
W=data.WORK
so=json.load(open(data.ARCWISE_JSON))
fu=json.load(open(os.path.join(os.path.dirname(data.ARCWISE_JSON),'arcwise_plat_full_with_diff.json')))
full={str(a['question_id']):a for a in fu}
def run(db,sql):
    c=sqlite3.connect(f'file:{db}?mode=ro',uri=True); c.text_factory=lambda b:b.decode('utf8','replace'); t=time.time()
    c.set_progress_handler(lambda:1 if time.time()-t>60 else 0,100000)
    try: return frozenset(c.execute(sql).fetchall())
    except Exception as e: return 'ERR '+str(e)[:60]
    finally: c.close()
n=lambda s:' '.join((s or '').lower().split()).rstrip(';')
C=collections.Counter(); rows=[]
for a in so:
    q=str(a['question_id']); d=dev[q]; db=data.db_path(data.DEV_DB_ROOT,a['db_id'])
    mini=a.get('original_SQL') or a['SQL']
    rc,rd,rm=run(db,a['SQL']),run(db,d['SQL']),run(db,mini)
    r=dict(q=q,has_os=bool(a.get('original_SQL')),q_same=n(a['question'])==n(d['question']),ev_same=n(a['evidence'])==n(d['evidence']),
      txt_c_d=n(a['SQL'])==n(d['SQL']),txt_m_d=n(mini)==n(d['SQL']),ex_c_d=rc==rd,ex_c_m=rc==rm,ex_m_d=rm==rd,
      err=[isinstance(x,str) for x in (rc,rd,rm)], empty=[(not isinstance(x,str)) and len(x)==0 for x in (rc,rd,rm)],
      full_os=('original_SQL' in full[q]), full_q=('original_question' in full[q]), full_ev=('original_evidence' in full[q]))
    rows.append(r)
json.dump(rows,open(W+'/aw_prov.json','w'))
T=len(rows)
for k in ('has_os','full_os','full_q','full_ev'): print(k,sum(r[k] for r in rows))
for k in ('q_same','ev_same','txt_c_d','txt_m_d','ex_c_d','ex_c_m','ex_m_d'): print('not',k,sum(not r[k] for r in rows),'of',T)
print('corr!=mini result, among has_os',sum((not r['ex_c_m']) and r['has_os'] for r in rows))
print('mini!=dev result & q or ev differ',sum((not r['ex_m_d']) and not(r['q_same'] and r['ev_same']) for r in rows))
print('corr!=dev result, text unchanged',sum((not r['ex_c_d']) and r['q_same'] and r['ev_same'] for r in rows))
print('errors c/d/m',[sum(r['err'][i] for r in rows) for i in range(3)],'empty',[sum(r['empty'][i] for r in rows) for i in range(3)])
print('full_os vs sql_only os same ids',sum(r['full_os'] and r['has_os'] for r in rows))
