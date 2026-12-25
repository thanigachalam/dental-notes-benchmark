import argparse
from r2_common import *
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);a=p.parse_args();r=load(a.dataset)
for i in range(5):
 m=rotation(i);write_csv(f'outputs/v23/fold_{i+1:02d}_manifest.csv',['note_id','split'],[(n,m[family(x['source_prompt_id'])]) for n,x in sorted(r.items())])
print('Five proposed manifests generated; run independent audit before use.')
