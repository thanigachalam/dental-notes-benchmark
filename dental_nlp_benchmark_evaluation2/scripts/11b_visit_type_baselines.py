import argparse,csv,json,statistics
from pathlib import Path
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score,accuracy_score
from r2_common import load,sha
from importlib import import_module
HASHES=import_module('11_visit_type_audit').HASHES
MASK='82a678a40d282a3e6a551dccd3f3d7d81d635dbaad4881652ee2b99f00609240'
def metrics(y,p,train,classes):
 if not set(p)<=set(train):raise ValueError('Prediction outside training classes')
 seen=[i for i,v in enumerate(y) if v in train]; acc=accuracy_score(y,p); ceiling=len(seen)/len(y)
 if acc>ceiling+1e-12:raise ValueError('Accuracy exceeds coverage')
 return dict(accuracy=acc,micro_f1=f1_score(y,p,labels=classes,average='micro',zero_division=0),macro_f1=f1_score(y,p,labels=classes,average='macro',zero_division=0),test_supported_macro_f1=f1_score(y,p,labels=sorted(set(y)),average='macro',zero_division=0),seen_records=len(seen),test_records=len(y),coverage=ceiling,seen_accuracy=accuracy_score([y[i] for i in seen],[p[i] for i in seen]) if seen else None)
def main():
 a=argparse.ArgumentParser();a.add_argument('--dataset',required=True,type=Path);a.add_argument('--masked',required=True,type=Path);a.add_argument('--pilot',action='store_true');args=a.parse_args();rows=load(args.dataset)
 if sha(args.masked)!=MASK:raise ValueError('Masked checksum')
 with args.masked.open() as f: m=[json.loads(l) for l in f]
 masked={r['note_id']:r['input_note'] for r in m}
 if len(m)!=20000 or masked.keys()!=rows.keys():raise ValueError('Masked IDs')
 classes=sorted({r['visit_type'] for r in rows.values()});out=Path('outputs/v28b_pilot' if args.pilot else 'outputs/v28b');out.mkdir(parents=True,exist_ok=True);results=[];details=[]
 for i,h in enumerate(HASHES[:1] if args.pilot else HASHES,1):
  path=Path(f'outputs/v23/fold_{i:02d}_manifest.csv')
  if sha(path)!=h:raise ValueError('Fold checksum')
  with path.open() as f: manifest=list(csv.DictReader(f))
  tr=[r['note_id'] for r in manifest if r['split']=='train'];te=[r['note_id'] for r in manifest if r['split']=='test'];ytr=[rows[k]['visit_type'] for k in tr];y=[rows[k]['visit_type'] for k in te];train=set(ytr)
  for variant,text in [('original',{k:r['input_note'] for k,r in rows.items()}),('masked',masked)]:
   vec=TfidfVectorizer(ngram_range=(1,2),min_df=2);x=vec.fit_transform([text[k] for k in tr]);z=vec.transform([text[k] for k in te]);major=sorted(Counter(ytr).items(),key=lambda kv:(-kv[1],kv[0]))[0][0]
   preds={'majority':[major]*len(te)}
   for name,model in [('logistic',LogisticRegression(C=1,max_iter=2000,random_state=42)),('svm',LinearSVC(C=1,random_state=42,dual='auto',max_iter=10000))]:
    model.fit(x,ytr);preds[name]=model.predict(z).tolist()
   for name,p in preds.items():
    r=dict(fold=i,variant=variant,method=name,**metrics(y,p,train,classes));results.append(r);print(r,flush=True)
    for c in classes:
     n=y.count(c);tp=sum(a==b==c for a,b in zip(y,p));details.append(dict(fold=i,variant=variant,method=name,label=c,train_supported=c in train,support=n,predicted=p.count(c),tp=tp,recall=tp/n if n else None))
 for name,data in [('visit_type_results.csv',results),('visit_type_per_class.csv',details)]:
  with (out/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 summary=[]
 for variant in ['original','masked']:
  for method in ['majority','logistic','svm']:
   g=[r for r in results if r['variant']==variant and r['method']==method];s=dict(variant=variant,method=method)
   for key in ['accuracy','micro_f1','macro_f1','test_supported_macro_f1','coverage','seen_accuracy']:
    v=[r[key] for r in g if r[key] is not None];s[key]={'mean':statistics.mean(v) if v else None,'sd':statistics.stdev(v) if len(v)>1 else None,'eligible_folds':len(v)}
   summary.append(s)
 (out/'visit_type_summary.json').write_text(json.dumps(dict(configurations=len(results),dataset_sha256=sha(args.dataset),masked_sha256=MASK,summary=summary),indent=2))
if __name__=='__main__':main()
