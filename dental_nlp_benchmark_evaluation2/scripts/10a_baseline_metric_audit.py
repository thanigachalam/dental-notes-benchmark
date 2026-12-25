"""Replay frozen v2.7 models; independently score aligned label sets."""
import importlib, csv, json, statistics, gzip, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
old=importlib.import_module('10_classical_baselines')

def independent(truth,pred,scope):
    counts={c:[0,0,0] for c in sorted(scope)}
    for a,b in zip(truth,pred,strict=True):
        for c in (a&b)&scope: counts[c][0]+=1
        for c in (b-a)&scope: counts[c][1]+=1
        for c in (a-b)&scope: counts[c][2]+=1
    def ratios(t,f,n):
        return (t/(t+f) if t+f else 0.,t/(t+n) if t+n else 0.,2*t/(2*t+f+n) if 2*t+f+n else 0.)
    totals=[sum(v[i] for v in counts.values()) for i in range(3)]
    macro=[statistics.mean(ratios(*v)[i] for v in counts.values()) if counts else 0. for i in range(3)]
    return counts,macro,ratios(*totals),totals

def verified_score(y,p,seen):
    if y.shape!=p.shape or len(seen)!=y.shape[1] or not np.isin(y,[0,1]).all() or not np.isin(p,[0,1]).all(): raise ValueError('Invalid aligned matrices')
    truth=[set(np.flatnonzero(r)) for r in y];pred=[set(np.flatnonzero(r)) for r in p]
    # Fixed per fold/task: complete codebook, and all train-supported labels.
    out={'exact_match':sum(a==b for a,b in zip(truth,pred))/len(truth),'seen_assignment_fraction':float(y[:,seen].sum()/y.sum())}
    totals={}
    for name,scope in [('all',set(range(y.shape[1]))),('seen',set(np.flatnonzero(seen))),('test_supported',set(np.flatnonzero(y.sum(axis=0)))),('seen_test_supported',set(np.flatnonzero(seen & (y.sum(axis=0)>0))))]:
        counts,macro,micro,total=independent(truth,pred,scope);totals[name]=total
        cols=sorted(scope);out[name+'_label_count']=len(cols)
        for avg,vals in [('macro',macro),('micro',micro)]:
            # Explicit labels also avoid sklearn's one-column binary ambiguity.
            if cols:
                yy=y[:,cols];pp=p[:,cols]
                if len(cols)==1: yy=np.column_stack([yy,np.zeros(len(y),dtype=int)]);pp=np.column_stack([pp,np.zeros(len(y),dtype=int)])
                check=precision_recall_fscore_support(yy,pp,labels=list(range(len(cols))),average=avg,zero_division=0)[:3]
                if not np.allclose(vals,check,atol=1e-12,rtol=0):raise ValueError(f'Independent disagreement {name} {avg}: {vals} {check}')
            for k,v in zip(['precision','recall','f1'],vals):out[f'{name}_{avg}_{k}']=float(v)
        for k,v in zip(['tp','fp','fn'],total):out[f'{name}_{k}']=v
    if any(a<b for a,b in zip(totals['all'],totals['seen'])):raise ValueError('Subset count violation')
    return out

def main():
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--dataset',required=True,type=Path);a.add_argument('--masked',required=True,type=Path);a.add_argument('--codebooks',type=Path,default=Path('../codebooks'));a.add_argument('--pilot',action='store_true');args=a.parse_args()
    out=Path('outputs/v27_1_pilot' if args.pilot else 'outputs/v27_1');out.mkdir(parents=True,exist_ok=True)
    rows=old.load(args.dataset)
    if old.sha(args.masked)!=old.MASK:raise ValueError('Masked hash')
    masked={}
    for line in args.masked.open():
        r=json.loads(line);i=r['note_id'];
        if i in masked:raise ValueError('Duplicate ID')
        masked[i]=r['input_note']
    if masked.keys()!=rows.keys():raise ValueError('ID mismatch')
    hashes=['18218c940150f71a246294ba22d545b726c8700032dc2da0df410174b22dbb19','edbba16898f58526000039e327d44a132ce3e22ac277e7acb89c938045114c14','437f41a4f38d705e75e04a958b4f699c1e31cd81c6690f2d21b7d53271c7c839','05af3c0abcb141ee0226e881e737f1294c8433fb31066c1dce969b8e76df6b7e','e6a7f3a1c2196b0bc54bb5fd816e1a672688406e5810c062b38029083e9466b0']
    results=[];per=[];replay=[]
    prior={(int(r['fold']),r['variant'],r['task'],r['method']):r for r in csv.DictReader(open('outputs/v27/baseline_results.csv'))}
    with gzip.open(out/'predictions_PRIVATE.jsonl.gz','wt') as evidence:
        for f in range(1,2 if args.pilot else 6):
            path=Path(f'outputs/v23/fold_{f:02d}_manifest.csv')
            if old.sha(path)!=hashes[f-1]:raise ValueError('Fold hash')
            manifest=list(csv.DictReader(path.open()));train=[r['note_id'] for r in manifest if r['split']=='train'];test=[r['note_id'] for r in manifest if r['split']=='test']
            if len(train)!=12000 or len(test)!=4000 or len(manifest)!=20000 or {r['note_id'] for r in manifest}!=rows.keys():raise ValueError('Manifest')
            for r in manifest:
                if r['split']!=old.rotation(f-1)[old.family(rows[r['note_id']]['source_prompt_id'])]:raise ValueError('Family split')
            for variant in ['original','masked']:
                text=lambda i:rows[i]['input_note'] if variant=='original' else masked[i]
                tr=[text(i) for i in train];te=[text(i) for i in test];vec=old.TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True);x=vec.fit_transform(tr);z=vec.transform(te)
                for task in old.BOOKS:
                    rx=old.rules(args.codebooks,task);vocab=sorted(rx);yt=old.encode([old.labels(rows[i],task) for i in train],vocab);y=old.encode([old.labels(rows[i],task) for i in test],vocab);seen=yt.sum(axis=0)>0
                    if any(not old.labels(r,task)<=set(vocab) for r in rows.values()):raise ValueError('Unknown label')
                    freq=np.zeros_like(y);freq[:,np.argmax(yt.sum(axis=0))]=1
                    rule=old.encode([{c for c,p in rx.items() if p.search(t)} for t in te],vocab)
                    for method,p in [('most_frequent',freq),('global_codebook',rule),('logistic',old.supervised(x,yt,z,'logistic')),('linear_svm',old.supervised(x,yt,z,'svm'))]:
                        key=dict(fold=f,variant=variant,task=task,method=method,seed=42)
                        if method!='global_codebook' and p[:,~seen].any():raise ValueError('Closed-set unseen prediction')
                        r=dict(key,**verified_score(y,p,seen));results.append(r)
                        legacy=old.score(y,p,seen);prev=prior[(f,variant,task,method)];diff=[k for k,v in legacy.items() if not np.isclose(float(prev[k]),v,atol=1e-10,rtol=0)]
                        replay.append(dict(key,legacy_matches=not diff,differing_fields=';'.join(diff)))
                        for j,c in enumerate(vocab):
                            t=int(((y[:,j]==1)&(p[:,j]==1)).sum());fp=int(((y[:,j]==0)&(p[:,j]==1)).sum());fn=int(((y[:,j]==1)&(p[:,j]==0)).sum());per.append(dict(key,label=c,seen=bool(seen[j]),tp=t,fp=fp,fn=fn,f1=2*t/(2*t+fp+fn) if 2*t+fp+fn else 0.))
                        for i,a,b in zip(test,y,p):evidence.write(json.dumps(dict(key,note_id=i,truth=[vocab[j] for j in np.flatnonzero(a)],prediction=[vocab[j] for j in np.flatnonzero(b)]))+'\n')
                        print(json.dumps(r),flush=True)
    def write(name,rr):
        with (out/name).open('w') as g:w=csv.DictWriter(g,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    write('baseline_results_verified.csv',results);write('per_label_metrics.csv',per);write('legacy_replay.csv',replay)
    groups=[];paired=[]
    for task in old.BOOKS:
        for method in ['most_frequent','global_codebook','logistic','linear_svm']:
            for variant in ['original','masked']:
                rr=[r for r in results if (r['task'],r['method'],r['variant'])==(task,method,variant)];d=dict(task=task,method=method,variant=variant,folds=len(rr))
                for k in rr[0]:
                    if k.endswith('_f1') or k=='exact_match':d[k+'_mean']=statistics.mean(r[k] for r in rr);d[k+'_sd']=statistics.stdev(r[k] for r in rr) if len(rr)>1 else None
                groups.append(d)
            for f in range(1,2 if args.pilot else 6):
                rr={r['variant']:r for r in results if (r['fold'],r['task'],r['method'])==(f,task,method)};paired.append(dict(fold=f,task=task,method=method,**{k+'_masked_minus_original':rr['masked'][k]-rr['original'][k] for k in rr['original'] if k.endswith('_f1') or k=='exact_match'}))
    write('paired_masking_comparison.csv',paired)
    (out/'baseline_summary_verified.json').write_text(json.dumps(dict(configurations=len(results),groups=groups),indent=2))
    (out/'metric_integrity_audit.json').write_text(json.dumps(dict(passed=True,configurations=len(results),legacy_replay_mismatches=sum(not r['legacy_matches'] for r in replay),dataset_sha256=old.sha(args.dataset),masked_sha256=old.sha(args.masked),scope='all=complete codebook; seen=train-supported; test_supported=test-positive; seen_test_supported=intersection; fixed across methods and variants',prediction_sha256=old.sha(out/'predictions_PRIVATE.jsonl.gz')),indent=2))
if __name__=='__main__':main()
