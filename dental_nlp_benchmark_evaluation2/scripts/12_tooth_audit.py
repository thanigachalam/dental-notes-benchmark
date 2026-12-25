import argparse,re,json
from collections import Counter
from pathlib import Path
from r2_common import load,family,sha,write_csv,report

def tooth_value(v):
    if isinstance(v,bool) or not isinstance(v,(str,int)): raise ValueError('invalid tooth identifier')
    s=str(v).strip().upper()
    if not re.fullmatch(r'[0-9]{1,3}|[A-Z]',s): raise ValueError('unsupported tooth identifier: '+s)
    return s

def mentions(text):
    return {tooth_value(x) for x in re.findall(r'(?<!\w)(?:#\s*|\btooth\s+(?:number\s+)?)(\d{1,3}|[A-T])\b',text,re.I)}

def audit(r):
    a=r.get('tooth_level'); text=r['input_note']
    if not isinstance(a,list) or not isinstance(text,str): raise ValueError('invalid schema')
    vals=[tooth_value(x['tooth_number']) for x in a]; gold=set(vals); pred=mentions(text)
    return dict(records=1,empty=int(not gold),duplicate_entries=len(vals)-len(gold),annotations=len(gold),explicit_mentions=len(pred),matched=len(gold&pred),annotation_without_match=len(gold-pred),mention_without_annotation=len(pred-gold),exact_set_match=int(gold==pred)),gold,pred

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);a=p.parse_args();rows=load(a.dataset);out=Path('outputs/v29'); totals=Counter(); groups={}; vocab=Counter(); detail=[]
    for n,r in rows.items():
        m,g,pred=audit(r);f=family(r['source_prompt_id']);totals.update(m);groups.setdefault(f,Counter()).update(m);vocab.update(g);detail.append([n,f,json.dumps(sorted(g)),json.dumps(sorted(pred))])
    keys=list(totals);write_csv(out/'tooth_family_audit.csv',['family']+keys,[[f]+[c[k] for k in keys] for f,c in sorted(groups.items())]);write_csv(out/'tooth_identifier_counts.csv',['identifier','records'],sorted(vocab.items()));write_csv(out/'tooth_evidence_PRIVATE.csv',['note_id','family','annotated','explicit_mentions'],detail);report(out/'tooth_audit.json',dict(passed=True,dataset_sha256=sha(a.dataset),totals=dict(totals),identifiers=sorted(vocab),scope='Explicit singular tooth/# mentions only; not clinical target validation or numbering-system verification.'))
if __name__=='__main__':main()
