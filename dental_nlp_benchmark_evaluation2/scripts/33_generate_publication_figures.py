#!/usr/bin/env python3
"""R2 publication figures; run from evaluation2 root. No training."""
import argparse, csv, hashlib, json, math, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from itertools import product
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True,type=Path); a=p.parse_args()
root=Path.cwd(); out=root/'outputs/v215a'; figs=root/'figures_r2'
assert not any(figs.glob('fig_r2_0*')), 'Existing figures: archive before rerunning'
out.mkdir(parents=True,exist_ok=True); figs.mkdir(parents=True,exist_ok=True)
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(a.dataset)=='038f98a264c3cf7a833ea63733b3f2ef03604ca9a78b76672a109f0927913f35', 'Dataset hash mismatch'
paths={k:Path(v) for k,v in {'mapping':'outputs/v21/family_mapping.csv','classical':'outputs/v27_1/baseline_results_verified.csv','alias':'outputs/v272/baseline_results_verified.csv','bert':'outputs/v214f/clinicalbert_test_results_verified.csv','variability':'outputs/v214g/clinicalbert_fold_seed_variability.csv'}.items()}
for i in range(1,6): paths[f'fold{i}']=Path(f'outputs/v23/fold_{i:02d}_manifest.csv')
def read(p):
    with open(p,newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
# Verify every plotted benchmark source against its frozen manifest.
for m,keys in [('family_disjoint_v23', [f'fold{i}' for i in range(1,6)]),('classical_baselines_v271',['classical']),('alias_aware_benchmarks_preliminary',['alias']),('clinicalbert_test_verification_v214f',['bert']),('clinicalbert_publication_v214g',['variability'])]:
    entries={}
    for line in Path(f'manifests/{m}.sha256').read_text().splitlines():
        h,n=line.split(maxsplit=1); entries[Path(n.lstrip('*'))]=h
    for k in keys: assert entries[paths[k]]==sha(paths[k]), k
mapping={r['source_prompt_id']:r['scenario_family'] for r in read(paths['mapping'])}
assert len(mapping)==120
notes={}; counts=Counter()
with a.dataset.open() as f:
    for line in f:
        r=json.loads(line); n=r['note_id']; assert n not in notes
        notes[n]=mapping[r['source_prompt_id']]; counts[r['source_prompt_id']]+=1
assert counts==Counter({r['source_prompt_id']:int(r['record_count']) for r in read(paths['mapping'])})
families=sorted(set(notes.values())); assert len(notes)==20000 and len(families)==10 and set(Counter(notes.values()).values())=={2000}
allocation=[]; tested=Counter(); plotted=[]
for i in range(1,6):
    rows=read(paths[f'fold{i}']); assert len(rows)==20000 and {r['note_id'] for r in rows}==set(notes)
    groups=defaultdict(Counter)
    for r in rows: groups[notes[r['note_id']]][r['split']]+=1
    roles=[]
    for fam in families:
        assert len(groups[fam])==1 and sum(groups[fam].values())==2000
        role=next(iter(groups[fam])); roles.append(role)
        if role=='test': tested[fam]+=1
        plotted.append(dict(figure='R2-1',fold=i,family=fam,role=role,value=2000))
    assert Counter(roles)=={'train':6,'val':2,'test':2} or Counter(roles)=={'train':6,'validation':2,'test':2}, Counter(roles)
    allocation.append(['validation' if x=='val' else x for x in roles])
assert tested==Counter({f:1 for f in families})
tasks=['diagnosis','procedure']; variants=['original','alias_aware']; folds=range(1,6); seeds=[42,123,2026]
classic={}
for k,v in [('classical','original'),('alias','alias_aware')]:
    for r in read(paths[k]):
        if r['variant']!=v: continue
        key=(r['task'],v,r['method'],int(r['fold'])); assert key not in classic
        assert int(r['all_label_count'])=={'diagnosis':49,'procedure':31}[r['task']]
        classic[key]=float(r['all_micro_f1'])
methods=sorted({k[2] for k in classic}); assert len(methods)==4 and set(classic)==set(product(tasks,variants,methods,folds)), methods
# Resolve names without silently substituting an unknown baseline.
def label(m):
    x=m.lower()
    if x=='most_frequent': return 'Majority'
    if 'codebook' in x or 'rule' in x: return 'Codebook'
    if 'svm' in x or 'svc' in x: return 'TF-IDF SVM'
    if 'logistic' in x or x in ('tfidf_lr','tfidf_logreg','tfidf_logistic_regression'): return 'TF-IDF LR'
    raise ValueError(f'Unknown method: {m}')
assert len({label(m) for m in methods})==4
methods=sorted(methods,key=lambda m:['Majority','Codebook','TF-IDF LR','TF-IDF SVM'].index(label(m)))
bert={}
for r in read(paths['bert']):
    if r['scope']!='all': continue
    key=(r['task'],r['variant'],int(r['fold']),int(r['seed'])); assert key not in bert
    assert int(r['records'])==4000 and int(r['label_count'])=={'diagnosis':49,'procedure':31}[r['task']]
    assert r['scope_defined'].lower()=='true'
    bert[key]=float(r['micro_f1'])
assert set(bert)==set(product(tasks,variants,folds,seeds))
assert all(math.isfinite(v) and 0<=v<=1 for v in [*classic.values(),*bert.values()])
var={}
for r in read(paths['variability']):
    if r['scope']=='all' and r['metric']=='micro_f1':
        key=(r['task'],r['variant'],int(r['fold'])); assert key not in var; var[key]=r
assert set(var)==set(product(tasks,variants,folds))
for key,r in var.items():
    vals=[bert[(*key,s)] for s in seeds]; assert int(r['seed_count'])==3
    for col,val in [('mean',st.mean(vals)),('seed_sd',st.stdev(vals)),('minimum',min(vals)),('maximum',max(vals))]:
        assert math.isclose(float(r[col]),val,abs_tol=1e-10), (key,col)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
colors=['#0072B2','#D55E00']; names=['Original','Alias-aware masked']
def save(fig,name):
    for ext in ['png','pdf','svg']: fig.savefig(figs/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
fig,ax=plt.subplots(figsize=(7.1,2.8)); rolecolors={'train':'#0072B2','validation':'#E69F00','test':'#009E73'}
for i,roles in enumerate(allocation):
    for j,role in enumerate(roles):
        ax.add_patch(plt.Rectangle((j,i),.95,.95,color=rolecolors[role])); ax.text(j+.475,i+.475,{'train':'Tr','validation':'V','test':'Te'}[role],ha='center',va='center',color='black' if role=='validation' else 'white')
ax.set(xlim=(0,10),ylim=(5,0),xticks=[j+.475 for j in range(10)],xticklabels=[f'F{j+1:02d}' for j in range(10)],yticks=[i+.475 for i in range(5)],yticklabels=[f'Fold {i+1}' for i in range(5)])
ax.tick_params(length=0); ax.spines[['left','bottom']].set_visible(False)
ax.legend(handles=[Patch(color=c,label=r.title()) for r,c in rolecolors.items()],loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,frameon=False)
fig.text(.5,.01,'12,000 training / 4,000 validation / 4,000 test records per fold',ha='center'); fig.subplots_adjust(bottom=.25)
save(fig,'fig_r2_01_family_disjoint_design')
fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),sharey=True)
for ax,t in zip(axes,tasks):
    for j,m in enumerate(methods+['Bio_ClinicalBERT']):
        for z,v in enumerate(variants):
            vals=[classic[t,v,m,f] for f in folds] if m in methods else [bert[t,v,f,s] for f in folds for s in seeds]
            mean=st.mean(vals); plotted.append(dict(figure='R2-2',task=t,variant=v,method=m,value=mean,n=len(vals)))
            ax.bar(j+(z-.5)*.36,mean,.34,color=colors[z],hatch='' if z==0 else '///',edgecolor='black',linewidth=.35)
    ax.set(title=t.title(),ylim=(0,1.05),xticks=range(5),xticklabels=[label(m) for m in methods]+['ClinicalBERT']); ax.tick_params(axis='x',labelrotation=35); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
axes[0].set_ylabel('Full-codebook micro-F1'); fig.legend(handles=[Patch(facecolor=c,edgecolor='black',hatch='' if z==0 else '///',label=names[z]) for z,c in enumerate(colors)],loc='upper center',ncol=2,frameon=False); fig.tight_layout(rect=(0,0,1,.89))
save(fig,'fig_r2_02_masking_comparison')
fig,axes=plt.subplots(1,2,figsize=(7.1,3.0),sharey=True)
for ax,t in zip(axes,tasks):
    for f in folds:
        for z,v in enumerate(variants):
            vals=[bert[t,v,f,s] for s in seeds]; x=f+(z-.5)*.32
            for j,(s,val) in enumerate(zip(seeds,vals)):
                ax.scatter(x+(j-1)*.045,val,color=colors[z],marker=['o','s','^'][j],s=15,alpha=.8,zorder=3); plotted.append(dict(figure='R2-3',task=t,variant=v,fold=f,seed=s,value=val))
            ax.errorbar(x,st.mean(vals),yerr=st.stdev(vals),fmt='D',color=colors[z],markeredgecolor='black',markersize=4,capsize=3,zorder=4)
            plotted.append(dict(figure='R2-3-summary',task=t,variant=v,fold=f,value=st.mean(vals),sd=st.stdev(vals),n=3))
    ax.set(title=t.title(),xticks=list(folds),xlabel='Partition',ylim=(-.12,1.08)); ax.grid(axis='y',alpha=.2); ax.axhline(0,color='gray',lw=.5)
axes[0].set_ylabel('Full-codebook micro-F1'); fig.legend(handles=[Patch(color=c,label=names[z]) for z,c in enumerate(colors)],loc='upper center',ncol=2,frameon=False); fig.tight_layout(rect=(0,0,1,.89))
save(fig,'fig_r2_03_clinicalbert_variability')
fields=sorted(set().union(*(r.keys() for r in plotted)))
with (out/'figure_source_data.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(plotted)
files=sorted(figs.glob('fig_r2_0*')); assert len(files)==9
report={'passed':True,'families':dict(zip([f'F{i+1:02d}' for i in range(10)],families)),'classical_configurations':len(classic),'clinicalbert_runs':len(bert),'plot_rows':dict(Counter(r['figure'] for r in plotted)),'source_sha256':{str(p):sha(p) for p in [a.dataset,*paths.values()]},'figure_sha256':{str(p.relative_to(root)):sha(p) for p in files},'matplotlib':matplotlib.__version__,'visual_inspection_completed':False}
(out/'figure_generation_audit.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
