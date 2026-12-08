"""Check global chronology and completed new experiments without rewriting inputs."""
import hashlib,json
from pathlib import Path
import numpy as np
p=Path('data/recsys_ml32m/gts_source');out=Path('results/final_gts')
m=json.loads((p/'manifest.json').read_text());T=m['cutoff_timestamp']
a=np.load(p/'training_split.npz');ts=a['timestamps'];users=a['user_indices'];items=a['item_indices'];catalog=a['raw_item_ids']
assert (ts<T).all()
records=json.loads((p/'query_records.json').read_text());sets={g:{r['raw_user'] for r in rows} for g,rows in records.items()}
assert [len(sets[g]) for g in ['model_validation','validation','test']]==[500,1000,5000]
assert all(not sets[x]&sets[y] for x,y in [('model_validation','validation'),('model_validation','test'),('validation','test')])
counts=np.bincount(users,minlength=len(a['raw_user_ids']));um={int(u):i for i,u in enumerate(a['raw_user_ids'])}
for rows in records.values():
 for r in rows:
  assert r['timestamp']>=T and counts[um[r['raw_user']]]>=3
  assert int(catalog[r['target']])==r['raw_target']
  assert r['target'] not in r['seen'] and r['target'] not in r['positive_history']
checks={'global_cutoff_timestamp':T,'train_max':int(ts.max()),'target_min':min(r['timestamp'] for rows in records.values() for r in rows),'all_train_before_cutoff':True,'all_targets_warm_and_at_or_after_cutoff':True,'no_target_in_seen_or_context':True,'disjoint_groups':True,'counts':m['counts'],'models':{}}
for name,folder in [('sasrec4','gts_sasrec4'),('twotower_large','gts_twotower_large')]:
 data=p.parent/folder;run=out/name;meta=json.loads((run/'metadata.json').read_text()); assert meta['host']=='research-worker'
 rows=[json.loads(s) for s in (run/'results.jsonl').read_text().splitlines()];assert len(rows)==meta['completed_configurations']==43
 for file,digest in meta['sha256'].items():
  h=hashlib.sha256((data/file).read_bytes()).hexdigest();assert h==digest,(name,file)
 first=np.full(len(catalog),np.iinfo(np.int64).max,dtype=np.int64);np.minimum.at(first,items,ts)
 f=np.load(run/'flat.npz');qt=np.array([r['timestamp'] for r in records['validation']+records['test']])[f['original_query_rows']]
 pred=f['predictions'];valid=pred>=0
 assert not ((first[np.maximum(pred,0)]>=qt[:,None])&valid).any()
 checks['models'][name]={'configurations':43,'input_hashes_verified':True,'exact_recommendations_have_past_training_support':True}
out.mkdir(exist_ok=True,parents=True);(out/'verification.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks))
