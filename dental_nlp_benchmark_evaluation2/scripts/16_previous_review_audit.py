import argparse,csv,json,hashlib
from pathlib import Path
from collections import defaultdict
from openpyxl import load_workbook
EXPECTED='038f98a264c3cf7a833ea63733b3f2ef03604ca9a78b76672a109f0927913f35'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--previous',nargs=2,required=True); a=p.parse_args()
 if sha(a.dataset)!=EXPECTED: raise ValueError('Dataset checksum mismatch')
 index=defaultdict(list); ids=set(); count=0
 with open(a.dataset,encoding='utf8') as f:
  for line in f:
   r=json.loads(line); count+=1; ids.add(r['note_id']); index[r['input_note']].append(r['note_id'])
 if count!=20000 or len(ids)!=20000: raise ValueError('Dataset count mismatch')
 out=Path('outputs/v211a'); out.mkdir(parents=True,exist_ok=True)
 evidence=[]; cohorts=[]; sources=[]; issues=[]
 for file in a.previous:
  w=load_workbook(file,read_only=True,data_only=True)
  rows=iter(w['Doctor_Review'].values); header=next(rows); col=header.index('input_note'); cohort=set(); notes=set(); n=0
  for rownum,row in enumerate(rows,2):
   note=row[col]; n+=1; notes.add(note); matches=index.get(note,[])
   if len(matches)!=1: issues.append({'file':file,'row':rownum,'match_count':len(matches)}); continue
   nid=matches[0]; cohort.add(nid); evidence.append({'note_id':nid,'source':file,'row':rownum,'narrative_sha256':hashlib.sha256(note.encode()).hexdigest()})
  w.close(); cohorts.append(cohort); sources.append({'file':file,'sha256':sha(file),'rows':n,'unique_narratives':len(notes),'matched_ids':len(cohort)})
 union=set.union(*cohorts); passed=not issues and all(s['rows']==s['unique_narratives']==s['matched_ids']==65 for s in sources) and cohorts[0]==cohorts[1] and len(union)==65
 audit={'dataset_sha256':EXPECTED,'dataset_records':count,'sources':sources,'issues':issues,'previous_unique_ids':len(union),'eligible_records':len(ids-union),'technical_checks_passed':passed,'cohort_completeness_verified':False,'sampling_authorized':False}
 (out/'previous_review_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 print(json.dumps(audit,indent=2))
 if not passed: raise SystemExit('FAIL: resolve matching issues before sampling')
 with (out/'previous_review_exclusion_ids.csv').open('w',newline='') as f:
  wr=csv.writer(f); wr.writerow(['note_id']); wr.writerows([x] for x in sorted(union))
 with (out/'previous_review_id_evidence.csv').open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=['note_id','source','row','narrative_sha256']); wr.writeheader(); wr.writerows(evidence)
 print('PASS: 65 historical IDs recovered; manual cohort confirmation still required')
if __name__=='__main__': main()
