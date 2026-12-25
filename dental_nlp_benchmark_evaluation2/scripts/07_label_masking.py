"""Fixed external codebook masking; no record-specific labels used."""
import argparse,csv,json,re,hashlib
from pathlib import Path
from collections import Counter

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def pattern(terms):
    return re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(t).replace(r'\ ',r'\s+') for t in sorted(set(terms),key=lambda x:(-len(x),x)))+r')(?!\w)',re.I)

def vocabulary(root):
    terms=set(); codes=set()
    for name,fields,code,n in [('icd10_cm_diagnosis_mappings_v21.csv',['diagnosis_text','summary_label'],'diagnosis_code',49),('internal_procedure_code_definitions_v21.csv',['procedure_text'],'procedure_code',31)]:
        with (root/name).open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        if len({r[code] for r in rows})!=n: raise ValueError('Unexpected codebook size')
        for r in rows:
            codes.add(r[code]); terms.update(r[k].strip() for k in fields if r[k].strip())
    return terms,codes

def mask(text,term_rx,code_rx):
    text,n=code_rx.subn('[MASK]',text); text,m=term_rx.subn('[MASK]',text)
    return text,n,m

def main():
    a=argparse.ArgumentParser();a.add_argument('--dataset',type=Path,required=True);a.add_argument('--codebooks',type=Path,default=Path('../codebooks'));args=a.parse_args()
    if digest(args.dataset)!='038f98a264c3cf7a833ea63733b3f2ef03604ca9a78b76672a109f0927913f35': raise ValueError('Dataset checksum mismatch')
    terms,codes=vocabulary(args.codebooks); tr=pattern(terms); cr=re.compile(r'(?<!\w)(?:'+ '|'.join(re.escape(c)+(r'(?:_\d{1,2})?' if c.startswith('PROC_') else '') for c in sorted(codes,key=lambda x:(-len(x),x)))+r')(?!\w)',re.I)
    out=Path('outputs/v24');out.mkdir(parents=True,exist_ok=True); stats=Counter(); seen=set(); temp=out/'masked_inputs.tmp'
    with args.dataset.open() as f,temp.open('w') as g:
        for line in f:
            r=json.loads(line); i=r['note_id']; text=r['input_note']; assert i not in seen; seen.add(i)
            masked,n,m=mask(text,tr,cr); stats.update({'records':1,'code_matches':n,'term_matches':m,'changed_records':int(masked!=text),'residual_records':int(bool(tr.search(masked) or cr.search(masked)))})
            g.write(json.dumps({'note_id':i,'input_note':masked},ensure_ascii=False)+'\n')
    if len(seen)!=20000 or stats['residual_records']: raise ValueError('Masking validation failed')
    dest=out/'masked_inputs.jsonl';temp.replace(dest)
    report=dict(stats);report.update({'dataset_sha256':digest(args.dataset),'masked_sha256':digest(dest),'codebook_hashes':{n:digest(args.codebooks/n) for n in ['icd10_cm_diagnosis_mappings_v21.csv','internal_procedure_code_definitions_v21.csv']},'terms':sorted(terms),'codes':sorted(codes),'scope':'Exact case-insensitive codebook terms only; synonyms and indirect cues may remain; clinical meaning may be removed.'})
    (out/'masking_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('terms','codes')},indent=2))
if __name__=='__main__':main()
