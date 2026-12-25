"""Explicit retained-attempt retry; never replace or duplicate a running sample."""
import argparse,subprocess,sys,time,fcntl
from common import ROOT,read,save
p=argparse.ArgumentParser();p.add_argument('--node',required=True);p.add_argument('--sample',required=True);a=p.parse_args()
plan=read(ROOT/'plan.json')
if a.sample not in plan['nodes'][a.node]:raise ValueError('Sample belongs to another host')
from pathlib import Path
folder=Path(plan['output'])/a.node/a.sample;folder.mkdir(parents=True,exist_ok=True)
with (folder/'launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 runs=sorted(p for p in folder.glob('attempt-*') if p.is_dir())
 if runs and not (runs[-1]/'summary.json').exists():raise RuntimeError('An unfinished attempt already exists')
 if runs and read(runs[-1]/'summary.json')['status']=='record_complete':raise RuntimeError('Already complete')
 out=folder/('attempt-%02d'%(len(runs)+1))
 with out.with_suffix('.log').open('ab') as log:
  c=subprocess.Popen([sys.executable,'-u','-B',str(ROOT/'collect.py'),'--sample',a.sample,'--output',str(out)],
   stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
 save(folder/'explicit_retry.json',{'pid':c.pid,'output':str(out),'at':time.time()})
 print({'node':a.node,'sample':a.sample,'pid':c.pid,'attempt':out.name})
