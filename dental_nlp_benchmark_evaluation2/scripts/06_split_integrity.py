import argparse
from r2_common import *
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);a=p.parse_args();r=load(a.dataset);results=[];coverage=[];test_seen=Counter();val_seen=Counter()
for i in range(5):
 path=Path(f'outputs/v23/fold_{i+1:02d}_manifest.csv');groups={s:set() for s in ('train','validation','test')};seen=set()
 with path.open() as f:
  for row in csv.DictReader(f):
   n,s=row['note_id'],row['split']
   if n in seen or n not in r or s not in groups:raise ValueError('Invalid allocation')
   seen.add(n);groups[s].add(n)
 if seen!=set(r):raise ValueError('Missing records')
 fam={s:{family(r[n]['source_prompt_id']) for n in ns} for s,ns in groups.items()};prom={s:{r[n]['source_prompt_id'] for n in ns} for s,ns in groups.items()}
 for j,s in enumerate(groups):
  for t in list(groups)[j+1:]:
   if fam[s]&fam[t] or prom[s]&prom[t]:raise ValueError('Overlap')
 if {s:len(ns) for s,ns in groups.items()}!={'train':12000,'validation':4000,'test':4000}:raise ValueError('Counts')
 if any(rotation(i)[f]!=s for s,fs in fam.items() for f in fs):raise ValueError('Rotation mismatch')
 test_seen.update(fam['test']);val_seen.update(fam['validation'])
 for task in ('diagnosis','procedure'):
  train=set().union(*(labels(r[n],task) for n in groups['train']))
  for s in ('validation','test'):
   sets=[labels(r[n],task) for n in groups[s]];v=set().union(*sets); unseen=v-train; total=sum(map(len,sets)); hits=sum(len(x&train) for x in sets)
   coverage.append((i+1,task,s,len(train),len(v),len(unseen),';'.join(sorted(unseen)),hits,total,hits/total if total else '',sum(bool(x-train) for x in sets)))
 results.append(dict(fold=i+1,counts={s:len(ns) for s,ns in groups.items()},families={s:sorted(fs) for s,fs in fam.items()},manifest_sha256=sha(path)))
if test_seen!=dict.fromkeys(FAMILIES,1) or val_seen!=dict.fromkeys(FAMILIES,1):raise ValueError('Rotation coverage')
write_csv('outputs/v23/split_label_coverage.csv',['fold','task','split','train_labels','split_labels','unseen_labels','unseen_label_codes','seen_label_assignments','total_label_assignments','seen_assignment_fraction','records_with_unseen_label'],coverage)
report('outputs/v23/split_integrity.json',dict(passed=True,folds=results,dataset_sha256=sha(a.dataset),scope='Record, prompt and family allocation only; text duplication audit pending'))
