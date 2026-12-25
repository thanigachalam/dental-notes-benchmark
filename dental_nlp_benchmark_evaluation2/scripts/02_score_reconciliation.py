import argparse,csv,json,pathlib,sys

def main():
 p=argparse.ArgumentParser(); p.add_argument('--repo',type=pathlib.Path,required=True); p.add_argument('--out',type=pathlib.Path,required=True); a=p.parse_args()
 base=a.repo/'dental_nlp_benchmark_evaluation'; src=base/'outputs/benchmarks/baseline_results.csv'; ref=base/'final_evidence/paper_outputs/benchmark_scores_SOURCE_CSV_VERIFIED.csv'
 with src.open() as f: rows=list(csv.DictReader(f))
 with ref.open() as f: archived=list(csv.DictReader(f))
 lookup={(r['task'].lower(),r['split'],r['model']):float(r['test_macro_f1']) for r in archived}; results=[]
 for r in rows:
  key=(r['task'],{'published_70_15_15.csv':'Published','prompt_disjoint.csv':'Prompt-ID-disjoint'}[r['split_manifest']],{'rule':'Rule-based','tfidf':'TF-IDF'}[r['model']]); value=float(r['macro_f1']); expected=lookup[key]; results.append(dict(task=key[0],split=key[1],model=key[2],macro_f1=value,archived=expected,match=abs(value-expected)<0.000005))
 passed=len(results)==8 and len({(r['task'],r['split'],r['model']) for r in results})==8 and all(r['match'] for r in results)
 a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(dict(passed=passed,scope='Classical baselines only; transformer and manuscript-wide checks pending',results=results),indent=2)+'\n'); print('Classical score reconciliation:',passed); return 0 if passed else 1
if __name__=='__main__':sys.exit(main())
