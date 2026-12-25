import ast,csv,json,re,hashlib
from pathlib import Path
from collections import Counter
FAMILIES=['P_'+x for x in 'EMERG_ABSCESS ENDO_CONSULT HYGIENE_RECALL IMPLANT_FU ORALSURG_EXT PED_RECALL PED_TRAUMA PERIO_MAINT PROSTHO_CROWN RESTORATIVE_CARIES'.split()]
HASH='038f98a264c3cf7a833ea63733b3f2ef03604ca9a78b76672a109f0927913f35'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def family(p):
 m=re.fullmatch(r'(P_[A-Z_]+)_(0[1-9]|1[0-2])',p)
 if not m or m[1] not in FAMILIES:raise ValueError(f'Invalid prompt {p}')
 return m[1]
def load(p):
 if sha(p)!=HASH:raise ValueError('Dataset checksum mismatch')
 rows={}
 with open(p,encoding='utf8') as f:
  for line in f:
   r=json.loads(line); n=r['note_id']; fam=family(r['source_prompt_id'])
   if n in rows:raise ValueError('Duplicate ID')
   rows[n]=r
 if len(rows)!=20000 or Counter(family(r['source_prompt_id']) for r in rows.values())!=dict.fromkeys(FAMILIES,2000):raise ValueError('Unexpected counts')
 if len({r['source_prompt_id'] for r in rows.values()})!=120:raise ValueError('Prompt count')
 return rows
def labels(r,task):
 k,c=('diagnoses','diagnosis_code') if task=='diagnosis' else ('procedures','procedure_code_base')
 if not isinstance(r[k],list):raise ValueError(k)
 out=set()
 for x in r[k]:
  v=x[c]
  if not isinstance(v,str) or not v.strip():raise ValueError(c)
  out.add(v)
 return out
def write_csv(p,header,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='',encoding='utf8') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
def report(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2)+'\n');print(json.dumps(obj,indent=2))
def generator_families(p):
 tree=ast.parse(Path(p).read_text()); found=[]
 for n in ast.walk(tree):
  if isinstance(n,ast.Dict):
   for k,v in zip(n.keys,n.values):
    if isinstance(k,ast.Constant) and k.value=='prompt_id' and isinstance(v,ast.Constant) and isinstance(v.value,str):found.append(v.value)
 if sorted(found)!=FAMILIES:raise ValueError(f'Generator definitions differ: {found}')
 return found
def rotation(i):
 test=set(FAMILIES[2*i:2*i+2]);j=(i+1)%5;val=set(FAMILIES[2*j:2*j+2]);return {f:'test' if f in test else 'validation' if f in val else 'train' for f in FAMILIES}
