import argparse, csv, json, re, hashlib, statistics
from pathlib import Path
from collections import Counter, defaultdict

def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(dataset,masked):
    for p,h in [(dataset,'038f98a264c3cf7a833ea63733b3f2ef03604ca9a78b76672a109f0927913f35'),(masked,'66aed20271c9a8f87d24f71a4e7d3a60323334e94ecfbe81bc7f4b58c97f8575')]:
        if digest(p)!=h:raise ValueError('Checksum mismatch: '+str(p))
    def read(p):
        d={}
        for line in Path(p).open():
            r=json.loads(line); i=r['note_id']
            if i in d or not isinstance(r['input_note'],str):raise ValueError('Invalid record')
            d[i]=r
        return d
    a,b=read(dataset),read(masked)
    if len(a)!=20000 or a.keys()!=b.keys():raise ValueError('ID mismatch')
    return a,b

def tokens(s,exclude=False):
    if exclude:s=re.sub(r'\[MASK\]', '',s,flags=re.I)
    return re.findall(r'\[mask\]|\b\w+\b',s.casefold())
def metrics(texts):
    vocab=set(); bi=set(); tri=set(); lengths=[]; mat=[]
    for ts in texts:
        lengths.append(len(ts));vocab.update(ts);bi.update(zip(ts,ts[1:]));tri.update(zip(ts,ts[1:],ts[2:]))
        if len(ts)>=50:
            c=Counter(ts[:50]); total=len(c)
            for i in range(50,len(ts)):
                old=ts[i-50];c[old]-=1
                if not c[old]:del c[old]
                c[ts[i]]+=1;total+=len(c)
            mat.append(total/(50*(len(ts)-49)))
    n=sum(lengths); q=statistics.quantiles(lengths,n=100,method='inclusive') if len(lengths)>1 else lengths*99
    return dict(records=len(lengths),tokens=n,vocabulary=len(vocab),ttr=len(vocab)/n if n else 0,mean_length=statistics.mean(lengths),median_length=statistics.median(lengths),sd_length=statistics.pstdev(lengths),p05=q[4],p95=q[94],unique_bigrams=len(bi),unique_trigrams=len(tri),mattr50=statistics.mean(mat) if mat else None,mattr_eligible=len(mat))
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--masked',default='outputs/v241/masked_inputs_alias_aware.jsonl');a=p.parse_args(); raw,masked=load(a.dataset,a.masked); groups=defaultdict(list)
    for i,r in raw.items():groups[re.sub(r'_\d{2}$','',r['source_prompt_id'])].append(i)
    rows=[]
    for variant,source,exclude in [('alias_aware',masked,False),('alias_aware_without_placeholder',masked,True)]:
        for family,ids in [('ALL',list(raw)),*sorted(groups.items())]:rows.append(dict(variant=variant,family=family,**metrics(tokens(source[i]['input_note'],exclude) for i in ids)))
    out=Path('outputs/v251');out.mkdir(parents=True,exist_ok=True)
    with (out/'lexical_diversity.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={'scope':'Unicode word tokens; casefolded; within-note 50-token MATTR averaged over eligible notes; ngrams never cross note boundaries','dataset_sha256':digest(a.dataset),'masked_sha256':digest(a.masked),'overall':[r for r in rows if r['family']=='ALL']};(out/'lexical_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
