"""Directive effect (all directives vs. base instructions, full pipeline, paired by seed and
question) on Corr-100 / Corr-42 under corrected and original gold, split by whether the
corrected instance rewords the question/evidence relative to dev.json."""
import glob
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
import analyze as an  # noqa: E402
import data  # noqa: E402
W=data.WORK
def lg(prefix,fn):
    L=[]
    for d in sorted(glob.glob(f"{W}/runs/{prefix}_s*")):
        p=os.path.join(d,fn)
        if os.path.exists(p):
            x=pd.read_csv(p); x['seed']=int(d.rsplit('_s',1)[1]); L.append(x)
    return pd.concat(L)
dev={int(d['question_id']):d for d in json.load(open(data.DEV_JSON))}
rows=data.load_eval_set('c142')
n=lambda s:' '.join((s or '').split()).lower()
chg=set(); 
for r in rows:
    d=dev[int(r['question_id'])]
    if n(r['question'])!=n(d['question']) or n(r.get('evidence'))!=n(d.get('evidence')): chg.add(r['key'])


def main():
    print('text-changed',len(chg),'of',len(rows), 'c100',sum(int(k[1:])>=42 for k in chg),'c42',sum(int(k[1:])<42 for k in chg))
    for fn,lab in (('results.csv','corrected gold'),('results_orig.csv','original gold')):
        B=lg('q14_cbase_c142',fn); A=lg('q14_call_c142',fn)
        for sub in ('c100','c42'):
            for filt in ('all','unchanged','changed'):
                a,b=an.subset(B,sub),an.subset(A,sub)
                if filt!='all':
                    f=(lambda k:k in chg) if filt=='changed' else (lambda k:k not in chg)
                    a=a[a.key.map(f)]; b=b[b.key.map(f)]
                if not len(a): continue
                r=an.paired(a,'fz_k4_sc',b,'fz_k4_sc')
                print(lab,sub,filt,'nq',a.key.nunique(),'base',round(a.fz_k4_sc.mean()*100,1),'all',round(b.fz_k4_sc.mean()*100,1),'diff',round(r['diff_pp'],1),r['q_pos'],r['q_neg'],round(r['sign_p'],3))


if __name__ == "__main__":
    main()
