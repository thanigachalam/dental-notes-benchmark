"""Exact prefix-filtered Jaccard join; no approximate candidate loss."""
import argparse,csv,json,re,sys,math
from collections import Counter,defaultdict
from pathlib import Path
from importlib import import_module
lex=import_module('08b_alias_aware_lexical_diversity')
TH=(80,90,95)
class DSU:
 def __init__(self,n): self.p=list(range(n))
 def find(self,x):
  while self.p[x]!=x: self.p[x]=self.p[self.p[x]];x=self.p[x]
  return x
 def union(self,a,b):
  a,b=self.find(a),self.find(b)
  if a!=b:self.p[b]=a

def pairs(sets,threshold=80):
 # Global rare-first ordering, prefix theorem for Jaccard >= threshold/100.
 freq=Counter(x for s in sets for x in s); index=defaultdict(list)
 for i,s in enumerate(sets):
  if not s:raise ValueError('Empty shingle set')
  prefix=sorted(s,key=lambda x:(freq[x],x))[:len(s)-(threshold*len(s)+99)//100+1]
  candidates=set(j for x in prefix for j in index[x])
  for j in sorted(candidates):
   t=sets[j]
   if 100*min(len(s),len(t))<threshold*max(len(s),len(t)):continue
   inter=len(s&t);union=len(s)+len(t)-inter
   if 100*inter>=threshold*union:yield j,i,inter,union
  for x in prefix:index[x].append(i)

def norm(s):return ' '.join(s.casefold().split())
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--masked',default='outputs/v241/masked_inputs_alias_aware.jsonl');a=p.parse_args()
 raw,masked=lex.load(a.dataset,a.masked);ids=sorted(raw);n=len(ids);families=[re.sub(r'_\d{2}$','',raw[i]['source_prompt_id']) for i in ids]
 folds=[]
 for k in range(1,6):
  path=Path(f'outputs/v23/fold_{k:02}_manifest.csv'); rr=list(csv.DictReader(path.open()));m={r['note_id']:r['split'] for r in rr}
  if len(rr)!=n or set(m)!=set(ids) or Counter(m.values())!={'train':12000,'val':4000,'test':4000} and Counter(m.values())!={'train':12000,'validation':4000,'test':4000}:raise ValueError(f'Invalid manifest {path}')
  folds.append([m[i].replace('validation','val') for i in ids])
 out=Path('outputs/v261');out.mkdir(parents=True,exist_ok=True); summaries=[];sizes=[];familyrows=[];cross=[];membership=[]
 for variant,source in [('alias_aware',masked)]:
  texts=[source[i]['input_note'] for i in ids]; methods=['exact','normalized',*map(str,TH)];ds={m:DSU(n) for m in methods};counts=Counter();cf=Counter();cp=Counter();affected=defaultdict(set)
  def edge(m,i,j):
   ds[m].union(i,j);counts[m]+=1;cf[m]+=families[i]!=families[j]
   for k,f in enumerate(folds,1):
    if f[i]!=f[j]:
     key=(m,k,'-'.join(sorted((f[i],f[j]))));cp[key]+=1;affected[key].update((i,j))
  for m,values in [('exact',texts),('normalized',map(norm,texts))]:
   groups=defaultdict(list)
   for i,t in enumerate(values):
    for j in groups[t]:edge(m,j,i)
    groups[t].append(i)
  sets=[]
  for t in texts:
   tok=lex.tokens(t);sets.append(set(zip(tok,tok[1:],tok[2:])))
  for i,j,num,den in pairs(sets):
   for t in TH:
    if 100*num>=t*den:edge(str(t),i,j)
  for m in methods:
   groups=defaultdict(list)
   for i in range(n):groups[ds[m].find(i)].append(i)
   hist=Counter(map(len,groups.values()));summaries.append(dict(variant=variant,method=m,records=n,clusters=len(groups),singletons=hist[1],multi_clusters=len(groups)-hist[1],records_in_multi=n-hist[1],largest=max(hist),direct_pairs=counts[m],cross_family_pairs=cf[m],cross_family_clusters=sum(len({families[i] for i in g})>1 for g in groups.values())))
   for s,c in sorted(hist.items()):sizes.append(dict(variant=variant,method=m,size=s,clusters=c))
   fc=Counter(families[i] for g in groups.values() if len(g)>1 for i in g)
   for f in sorted(set(families)):familyrows.append(dict(variant=variant,method=m,family=f,records_in_multi=fc[f]))
   for k in range(1,6):
    for pair in ('test-train','test-val','train-val'):
     key=(m,k,pair);cross.append(dict(variant=variant,method=m,fold=k,partitions=pair,direct_pairs=cp[key],affected_records=len(affected[key])))
   for g in groups.values():
    for i in g:membership.append(dict(variant=variant,method=m,note_id=ids[i],cluster_id=ids[min(g)],cluster_size=len(g)))
  print('Completed',variant,flush=True)
 def write(name,rows):
  with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write('cluster_size_distribution.csv',sizes);write('family_cluster_statistics.csv',familyrows);write('cross_split_overlap.csv',cross);write('similarity_threshold_analysis.csv',[r for r in summaries if r['method'].isdigit()]);write('cluster_membership_PRIVATE.csv',membership)
 report=dict(scope='Exact raw text; casefold and whitespace normalization; exact prefix-filtered token trigram set Jaccard join; connected components are transitive, not cliques.',dataset_sha256=lex.digest(a.dataset),masked_sha256=lex.digest(a.masked),results=summaries)
 (out/'cluster_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
