"""Read-only visit-type feasibility gate; no model training."""
import argparse,csv,json
from pathlib import Path
from collections import Counter
from r2_common import load,sha,family,rotation,write_csv,report
HASHES=['18218c940150f71a246294ba22d545b726c8700032dc2da0df410174b22dbb19','edbba16898f58526000039e327d44a132ce3e22ac277e7acb89c938045114c14','437f41a4f38d705e75e04a958b4f699c1e31cd81c6690f2d21b7d53271c7c839','05af3c0abcb141ee0226e881e737f1294c8433fb31066c1dce969b8e76df6b7e','e6a7f3a1c2196b0bc54bb5fd816e1a672688406e5810c062b38029083e9466b0']
def target(r):
 v=r['visit_type']
 if not isinstance(v,str) or not v.strip():raise ValueError('Invalid visit_type')
 return v

def coverage(train,test):
 a,b=Counter(train),Counter(test);seen=sum(n for k,n in b.items() if k in a)
 return len(a),len(b),len(set(b)-set(a)),seen,len(test),seen/len(test),sorted(set(b)-set(a))
def main():
 a=argparse.ArgumentParser();a.add_argument('--dataset',required=True,type=Path);args=a.parse_args();rows=load(args.dataset);out=Path('outputs/v28');out.mkdir(parents=True,exist_ok=True)
 counts=Counter((family(r['source_prompt_id']),target(r)) for r in rows.values());write_csv(out/'visit_type_family_counts.csv',['family','visit_type','records'],[(*k,n) for k,n in sorted(counts.items())]);results=[]
 for i,h in enumerate(HASHES):
  p=Path(f'outputs/v23/fold_{i+1:02d}_manifest.csv');
  if sha(p)!=h:raise ValueError('Fold checksum')
  with p.open() as f:m=list(csv.DictReader(f))
  if len(m)!=20000 or {r['note_id'] for r in m}!=rows.keys():raise ValueError('Manifest IDs')
  groups={k:[] for k in ['train','validation','test']}
  for r in m:
   row=rows[r['note_id']];k=r['split']
   if k!=rotation(i)[family(row['source_prompt_id'])]:raise ValueError('Family allocation')
   groups[k].append(target(row))
  if [len(groups[k]) for k in groups]!=[12000,4000,4000]:raise ValueError('Partition counts')
  for split in ['validation','test']:results.append((i+1,split,*coverage(groups['train'],groups[split])))
 write_csv(out/'visit_type_fold_coverage.csv',['fold','split','train_classes','split_classes','unseen_classes','seen_records','records','seen_fraction','unseen_labels'],[(*r[:-1],json.dumps(r[-1])) for r in results]);test=[r for r in results if r[1]=='test'];seen=sum(r[5] for r in test)
 report(out/'visit_type_audit.json',{'passed':True,'dataset_sha256':sha(args.dataset),'records':len(rows),'classes':sorted({target(r) for r in rows.values()}),'test_seen_records':seen,'test_records':20000,'test_seen_fraction':seen/20000,'decision':'structurally unsupported closed-set test' if seen==0 else 'baseline evaluation feasible with explicit unseen-class reporting','scope':'coverage only; no model performance'})
if __name__=='__main__':main()
