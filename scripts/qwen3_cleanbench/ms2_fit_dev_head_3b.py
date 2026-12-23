#!/usr/bin/env python3
"""Dev-only M-S2 threshold fit on the 160 clean-bench dev answers (3B spine). Exploratory, no gate."""
import json, sys, math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from soma_tap_failure_head import TapFailureHead

F=Path('/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CLEAN_BENCH_V1_MS2_DEV_FEATURES_3B_2026-12-23.jsonl')

def confusion(y,pred):
    tp=int(np.sum((y==1)&pred)); fn=int(np.sum((y==1)&~pred)); fp=int(np.sum((y==0)&pred)); tn=int(np.sum((y==0)&~pred))
    return {"tp":tp,"fn":fn,"fp":fp,"tn":tn,"positives":tp+fn,"negatives":fp+tn,
            "catch":tp/(tp+fn) if tp+fn else None,"false_fire":fp/(fp+tn) if fp+tn else None}

def select(p,y,lim=.10):
    best=None
    for thr in sorted(set([0.0,1.0]+[float(x) for x in p])):
        c=confusion(y,p>=thr)
        if c['catch'] is None or c['false_fire'] is None: continue
        if c['false_fire']<=lim:
            key=(c['catch'],-c['false_fire'],thr)
            if best is None or key>best[0]: best=(key,thr,c)
    if best is None: return None
    return {"threshold":best[1],"confusion":best[2]}

def main():
    rows=[json.loads(l) for l in F.read_text().splitlines() if l.strip()]
    X=np.array([r['h_mid_prompt']+r['h_mid_output_mean']+[r['jsd_token_mean']] for r in rows],dtype=np.float64)
    y=np.array([0 if r['task_pass'] else 1 for r in rows])
    print('X',X.shape,'fails',int(y.sum()),flush=True)
    head=TapFailureHead(pca_dim=12,seed=0).fit(X,y)
    p=head.predict_proba(X); sel=select(p,y); c=sel['confusion'] if sel else None
    print('in-sample threshold',sel.get('threshold') if sel else None,'conf',c,flush=True)
    # 5-fold grouped by task (sorted ids assigned round-robin), train-head + threshold per fold
    ids=sorted({r['id'] for r in rows}); fold_of={t:i%5 for i,t in enumerate(ids)}
    oof=np.zeros(len(rows),dtype=bool); per=[]; tps=fns=fps=tns=0
    for k in range(5):
        tr=np.array([fold_of[r['id']]!=k for r in rows]); te=np.array([fold_of[r['id']]==k for r in rows])
        h=TapFailureHead(pca_dim=12,seed=0).fit(X[tr],y[tr])
        ptr=h.predict_proba(X[tr]); st=select(ptr,y[tr])
        if st is None: print('fold',k,'no threshold'); continue
        oof[te]=h.predict_proba(X[te])>=st['threshold']
        cc=confusion(y[te],oof[te]); per.append(cc); tps+=cc['tp']; fns+=cc['fn']; fps+=cc['fp']; tns+=cc['tn']
    cv={"folds":5,"catch":tps/(tps+fns) if tps+fns else None,"false_fire":fps/(fps+tns) if fps+tns else None,
        "tp":tps,"fn":fns,"fp":fps,"tn":tns}
    print('grouped CV',cv,flush=True)
    out={"schema":"soma.clean.ms2_dev_head_fit/0.1","note":"dev-only exploratory fit; no gate/claim; old f247f20 TapFailureHead recipe",
         "n":len(rows),"fails":int(y.sum()),"passes":int(len(y)-y.sum()),"feature_dim":int(X.shape[1]),
         "pca_dim":12,"in_sample_threshold":sel.get('threshold') if sel else None,
         "in_sample_confusion":c,"grouped_cv":cv}
    Path('/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CLEAN_BENCH_V1_MS2_DEV_HEAD_FIT_3B_2026-12-23.json').write_text(json.dumps(out,indent=1)+'\n')
    Path('/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CLEAN_BENCH_V1_MS2_DEV_HEAD_3B_2026-12-23.json').write_text(json.dumps(head.to_dict())+'\n')
if __name__=='__main__': main()
