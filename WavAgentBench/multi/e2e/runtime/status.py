"""On-demand progress; each sample is counted by its latest retained attempt."""
import argparse
from collections import Counter
from pathlib import Path
import json,time
from common import ROOT,read,save
p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['benchmark','training'],default='benchmark');args=p.parse_args()
if args.dataset=='benchmark':
 rows=read(ROOT/'manifest.json')['records'];plan=read(ROOT/'plan.json');output=Path(plan['output'])
else:
 plan=next(p for p in read(ROOT/'parallel_plan.json')['phases'] if p['name']=='training')
 rows=read(plan['manifest'])['records'];output=Path(plan['output'])
samples=[]
for row in rows:
 candidates=[p for p in output.glob('node*/'+row['sample_id']+'/attempt-*') if p.is_dir()]
 if not candidates:continue
 p=max(candidates,key=lambda x:x.name)
 if (p/'summary.json').exists():
  d=read(p/'summary.json');status=d['status']
 elif (p/'status.json').exists():
  d=read(p/'status.json');status=d['phase']
 else:d={};status='starting'
 samples.append({'sample_id':row['sample_id'],'split':row['split'],'domain':row['domain'],
   'status':status,'directory':str(p),'coverage':d.get('coverage'),
   'native_score':(d.get('native_evaluation') or {}).get('task_score')})
report={'at':time.time(),'dataset':args.dataset,'total':len(rows),'counts':dict(Counter(x['status'] for x in samples)),
 'not_started':len(rows)-len(samples),'samples':samples}
save(ROOT/'runs'/('progress.json' if args.dataset=='benchmark' else 'training_progress.json'),report)
print(json.dumps({k:v for k,v in report.items() if k!='samples'},ensure_ascii=False,indent=2))
