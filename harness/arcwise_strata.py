"""Arcwise: accuracy of one run under the three gold versions (corr / mini / dev), overall,
by whether the wording matches dev.json, and on the SQL-corrected entries, with exact
question-level sign tests. Usage: python arcwise_strata.py <run_dir_name>"""
import json
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
import analyze as an  # noqa: E402
import data  # noqa: E402
W=data.WORK; run=sys.argv[1] if len(sys.argv)>1 else 'q14_cbase_aw_s4407'
d={r['q']:r for r in json.load(open(W+'/aw_prov.json'))}
res={g:pd.read_csv(f"{W}/runs/{run}/results{sfx}.csv").set_index('key') for g,sfx in (('corr',''),('mini','_mini'),('dev','_orig'))}
keys=res['corr'].index
txt_same=[k for k in keys if d[k[1:]]['q_same'] and d[k[1:]]['ev_same']]
txt_diff=[k for k in keys if k not in set(txt_same)]
corr_edit=[k for k in keys if d[k[1:]]['has_os']]
rngd=np.random.default_rng(0)
for name,ks in (('all',list(keys)),('text same as dev.json',txt_same),('text differs',txt_diff),('SQL-corrected entries',corr_edit)):
    out=[]
    for g in ('corr','mini','dev'):
        v=res[g].loc[ks,'fz_k4_sc'].values.astype(float); out.append((g,round(v.mean()*100,1)))
    d1=(res['corr'].loc[ks,'fz_k4_sc'].values.astype(float)-res['mini'].loc[ks,'fz_k4_sc'].values.astype(float))
    d2=(res['mini'].loc[ks,'fz_k4_sc'].values.astype(float)-res['dev'].loc[ks,'fz_k4_sc'].values.astype(float))
    f=lambda x:(int((x>0).sum()),int((x<0).sum()),round(an.binom_two_sided(min(int((x>0).sum()),int((x<0).sum())),int((x!=0).sum())),3))
    print(name,'n',len(ks),out,'corr-mini (up,down,p)',f(d1),'mini-dev',f(d2))
