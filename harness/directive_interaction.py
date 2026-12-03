"""Per-question interaction: directive effect under corrected gold minus under original gold,
with a question bootstrap interval and an exact sign test."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import analyze as an  # noqa: E402
from directive_by_gold import lg, chg  # noqa: E402
D={}
for fn,g in (('results.csv','corr'),('results_orig.csv','orig')):
    B=lg('q14_cbase_c142',fn); A=lg('q14_call_c142',fn)
    for s in ('c100','c42'):
        a=an.subset(A,s).groupby('key').fz_k4_sc.mean(); b=an.subset(B,s).groupby('key').fz_k4_sc.mean()
        D[(s,g)]=(a-b)
rng=np.random.default_rng(1)
for s in ('c42','c100'):
    for filt in ('all','unchanged'):
        c,o=D[(s,'corr')],D[(s,'orig')]
        k=c.index if filt=='all' else [x for x in c.index if x not in chg]
        di=(c-o).loc[list(k)]
        pos,neg=int((di>1e-9).sum()),int((di<-1e-9).sum())
        bs=rng.choice(di.values,(10000,len(di))).mean(1)*100
        print(s,filt,'n',len(di),'diff corr-orig of directive effect',round(di.mean()*100,1),'CI',np.percentile(bs,[2.5,97.5]).round(1),'q corr-better',pos,'q orig-better',neg,'p',round(an.binom_two_sided(min(pos,neg),pos+neg),3))
