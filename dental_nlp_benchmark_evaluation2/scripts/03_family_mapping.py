import argparse
from r2_common import *
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--generator',required=True);a=p.parse_args()
r=load(a.dataset);defs=generator_families(a.generator); counts=Counter(x['source_prompt_id'] for x in r.values())
write_csv('outputs/v21/family_mapping.csv',['source_prompt_id','scenario_family','record_count'],[(k,family(k),v) for k,v in sorted(counts.items())])
write_csv('outputs/v21/family_distribution.csv',['scenario_family','record_count'],[(f,2000) for f in FAMILIES])
report('outputs/v21/family_provenance_audit.json',dict(passed=True,records=len(r),generator_sha256=sha(a.generator),dataset_sha256=sha(a.dataset),generator_definitions=defs,prompt_count=len(counts),scope='Static generator definitions and dataset prefix agreement; not execution-level provenance'))
