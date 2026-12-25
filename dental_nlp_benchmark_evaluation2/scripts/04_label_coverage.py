import argparse
from r2_common import *
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);a=p.parse_args();r=load(a.dataset);summary={};exclusive=[]
for task in ('diagnosis','procedure'):
 c=Counter((family(x['source_prompt_id']),l) for x in r.values() for l in labels(x,task)); vocab=sorted({l for f,l in c}); empty=sum(not labels(x,task) for x in r.values())
 write_csv(f'outputs/v22/{task}_family_coverage.csv',['label',*FAMILIES,'total'],[(l,*[c[f,l] for f in FAMILIES],sum(c[f,l] for f in FAMILIES)) for l in vocab])
 ex=[(task,l,next(f for f in FAMILIES if c[f,l])) for l in vocab if sum(bool(c[f,l]) for f in FAMILIES)==1];exclusive+=ex
 summary[task]=dict(unique_labels=len(vocab),expected_historical_labels=49 if task=='diagnosis' else 31,empty_records=empty,exclusive_labels=len(ex))
write_csv('outputs/v22/family_exclusive_labels.csv',['task','label','family'],exclusive);report('outputs/v22/label_coverage_summary.json',summary)
