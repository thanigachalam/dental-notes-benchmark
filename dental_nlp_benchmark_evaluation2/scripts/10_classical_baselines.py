import argparse,csv,json,re,sys,statistics,platform
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_recall_fscore_support
from r2_common import load,labels,sha,rotation,family
MASK='82a678a40d282a3e6a551dccd3f3d7d81d635dbaad4881652ee2b99f00609240'
BOOKS={'diagnosis':('icd10_cm_diagnosis_mappings_v21.csv','diagnosis_code',['diagnosis_text','summary_label'],'f0aff763e6bf94ce49c132f943e0e94333eb41e448d71ca2d1f323e12464b167'),'procedure':('internal_procedure_code_definitions_v21.csv','procedure_code',['procedure_text'],'e54a3b5ae82946032ccc22a6356f60ec84ca641ea33ee092d6e8105d2a828e96')}
def encode(sets,vocab):return np.array([[int(c in s) for c in vocab] for s in sets],dtype=np.int8)
def score(y,p,seen):
 out={'exact_match':float(np.mean(np.all(y==p,axis=1))),'seen_assignment_fraction':float(y[:,seen].sum()/y.sum()) if y.sum() else 0.0}
 for scope,cols in [('all',np.flatnonzero((y+p).sum(axis=0))),('seen',np.flatnonzero(seen & ((y+p).sum(axis=0)>0)))]:
  out[scope+'_label_count']=len(cols)
  for avg in ['macro','micro']:
   vals=precision_recall_fscore_support(y[:,cols],p[:,cols],average=avg,zero_division=0)[:3] if len(cols) else (0.,0.,0.)
   for k,v in zip(['precision','recall','f1'],vals):out[f'{scope}_{avg}_{k}']=float(v)
 return out
def rules(root,task):
 name,code,fields,h=BOOKS[task]; path=root/name
 if sha(path)!=h:raise ValueError('Codebook checksum mismatch')
 with path.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
 return {r[code]:re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(t).replace(r'\ ',r'\s+') for t in [r[code]]+[r[k].strip() for k in fields if r[k].strip()])+r')(?!\w)',re.I) for r in rows}
def supervised(x,y,z,kind):
 p=np.zeros((z.shape[0],y.shape[1]),dtype=np.int8)
 for j in range(y.shape[1]):
  col=y[:,j]
  if col.min()==col.max():p[:,j]=col[0];continue
  m=LogisticRegression(C=1,max_iter=2000,random_state=42,solver='liblinear') if kind=='logistic' else LinearSVC(C=1,dual=True,max_iter=10000,random_state=42)
  m.fit(x,col);p[:,j]=m.predict(z)
 return p
def main():
 a=argparse.ArgumentParser();a.add_argument('--dataset',required=True,type=Path);a.add_argument('--masked',required=True,type=Path);a.add_argument('--codebooks',type=Path,default=Path('../codebooks'));a.add_argument('--pilot',action='store_true');args=a.parse_args()
 rows=load(args.dataset)
 if sha(args.masked)!=MASK:raise ValueError('Masked checksum mismatch')
 masked={}
 for line in args.masked.open():
  r=json.loads(line);i=r['note_id']
  if i in masked:raise ValueError('Duplicate masked ID')
  masked[i]=r['input_note']
 if masked.keys()!=rows.keys():raise ValueError('ID mismatch')
 hashes=['18218c940150f71a246294ba22d545b726c8700032dc2da0df410174b22dbb19','edbba16898f58526000039e327d44a132ce3e22ac277e7acb89c938045114c14','437f41a4f38d705e75e04a958b4f699c1e31cd81c6690f2d21b7d53271c7c839','05af3c0abcb141ee0226e881e737f1294c8433fb31066c1dce969b8e76df6b7e','e6a7f3a1c2196b0bc54bb5fd816e1a672688406e5810c062b38029083e9466b0']
 out=Path('outputs/v27_pilot' if args.pilot else 'outputs/v27');out.mkdir(parents=True,exist_ok=True); results=[]
 for f in range(1,2 if args.pilot else 6):
  path=Path(f'outputs/v23/fold_{f:02d}_manifest.csv')
  if sha(path)!=hashes[f-1]:raise ValueError('Fold hash mismatch')
  with path.open() as g: manifest=list(csv.DictReader(g))
  if len(manifest)!=20000 or {r['note_id'] for r in manifest}!=rows.keys():raise ValueError('Manifest IDs')
  for r in manifest:
   if r['split']!=rotation(f-1)[family(rows[r['note_id']]['source_prompt_id'])]:raise ValueError('Split mismatch')
  train=[r['note_id'] for r in manifest if r['split']=='train'];test=[r['note_id'] for r in manifest if r['split']=='test']
  for variant in ['original','masked']:
   text=lambda i:rows[i]['input_note'] if variant=='original' else masked[i]
   tr=[text(i) for i in train];te=[text(i) for i in test];vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True);x=vec.fit_transform(tr);z=vec.transform(te)
   for task in BOOKS:
    rx=rules(args.codebooks,task);vocab=sorted(rx);yt=encode([labels(rows[i],task) for i in train],vocab);y=encode([labels(rows[i],task) for i in test],vocab);seen=yt.sum(axis=0)>0
    if any(not labels(r,task)<=set(vocab) for r in rows.values()):raise ValueError('Unknown target')
    freq=np.zeros_like(y);freq[:,np.argmax(yt.sum(axis=0))]=1
    rule=encode([{c for c,p in rx.items() if p.search(t)} for t in te],vocab)
    for method,p in [('most_frequent',freq),('global_codebook',rule),('logistic',supervised(x,yt,z,'logistic')),('linear_svm',supervised(x,yt,z,'svm'))]:
     result=dict(fold=f,variant=variant,task=task,method=method,seed=42,**score(y,p,seen));results.append(result);print(json.dumps(result),flush=True)
 with (out/'baseline_results.csv').open('w') as g:w=csv.DictWriter(g,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 groups=[]
 for key in sorted({(r['variant'],r['task'],r['method']) for r in results}):
  rr=[r for r in results if (r['variant'],r['task'],r['method'])==key];d=dict(zip(['variant','task','method'],key));d['folds']=len(rr)
  for k in ['all_macro_f1','all_micro_f1','seen_macro_f1','seen_micro_f1','exact_match']:
   d[k+'_mean']=statistics.mean(r[k] for r in rr);d[k+'_sd']=statistics.stdev(r[k] for r in rr) if len(rr)>1 else None
  groups.append(d)
 (out/'baseline_summary.json').write_text(json.dumps({'configurations':len(results),'python':platform.python_version(),'dataset_sha256':sha(args.dataset),'masked_sha256':sha(args.masked),'groups':groups},indent=2))
if __name__=='__main__':main()
