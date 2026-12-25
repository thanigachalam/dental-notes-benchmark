import argparse, hashlib, json, pathlib, collections, sys
EXPECTED='038f98a264c3cf7a833ea63733b3f2ef03604ca9a78b76672a109f0927913f35'
def audit(path):
    h=hashlib.sha256(); ids=set(); prompts=collections.Counter(); errors=[]; n=0
    with open(path,'rb') as f:
        for i,line in enumerate(f,1):
            h.update(line)
            try:
                r=json.loads(line); n+=1
                for k in ('note_id','source_prompt_id','input_note'):
                    if not isinstance(r.get(k),str) or not r[k].strip(): raise ValueError('missing or invalid '+k)
                if r['note_id'] in ids: raise ValueError('duplicate note_id')
                ids.add(r['note_id']); prompts[r['source_prompt_id']]+=1
            except (ValueError,TypeError,AttributeError) as e: errors.append({'line':i,'error':str(e)})
    digest=h.hexdigest()
    return dict(sha256=digest,expected_sha256=EXPECTED,records=n,unique_ids=len(ids),prompt_count=len(prompts),prompt_counts=dict(sorted(prompts.items())),errors=errors,passed=digest==EXPECTED and n==20000 and len(ids)==20000 and len(prompts)==120 and not errors)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True,type=pathlib.Path); p.add_argument('--out',required=True,type=pathlib.Path); a=p.parse_args()
    if a.out.resolve()==a.dataset.resolve(): p.error('output must differ from input')
    r=audit(a.dataset); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(r,indent=2)+'\n'); print(json.dumps({k:v for k,v in r.items() if k not in ('prompt_counts','errors')},indent=2)); return 0 if r['passed'] else 1
if __name__=='__main__': sys.exit(main())
