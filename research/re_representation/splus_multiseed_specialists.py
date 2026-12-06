"""Three independent S+ left/right evolutionary pairs followed by native lambda bridges.
No byte-order changes. Each directional lifetime is frozen; bridge banks frozen.
"""
import argparse,json,os,subprocess,sys,time,concurrent.futures
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

def export_bank(source,output):
 source=Path(source);payload=source.read_bytes();raw=read_z_artifact(source);m=AgentSPlus.from_data(raw['champion']);d=m.base.to_data();d.update(embedding=m.embedding,expectations=m.expectations);bank=AgentS.from_data(d);write_json(output,bank.to_data());assert source.read_bytes()==payload
 return m

def run(root,population=1000,generations=1000,episodes=500):
 root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True);seeds=[11,23,37]
 config=dict(model='agent-s-plus',seeds=seeds,directions=['left','right'],population=population,generations=generations,bridge_generations=generations,episodes=episodes,learning='off',speciation=True,backend='native CPU',environment='original -20..20',action_order='existing wire-sorted batch; intentionally unchanged',bridge='existing coherent S bridge over materialized frozen S+ banks; controller internal-only',bank_provenance='complete original S+ champions preserved alongside materialized execution banks',selection='training score only; held-out not used to pick parents',same_seed_within_pair=True,independent_seed_pairs=True)
 write_json(root/'config.json',config)
 def start(directory,module,extra):
  cmd=[sys.executable,'-u','-m',module,'--workspace-directory',str(directory),'--population',str(population),'--generations',str(generations),'--episodes',str(episodes),'--learning','off','--speciation','--backend','native']+extra
  log=open(directory.with_suffix('.log'),'a');child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT);return child,log
 def worker(seed):
  pair=root/f'seed-{seed}';pair.mkdir(exist_ok=True);children=[]
  for side in ['left','right']:
   directory=pair/side
   if directory.exists():raise ValueError('Fresh run directory required: '+str(directory))
   child,log=start(directory,'static_agent_training.experimental.agent_s_plus_training',['--seed',str(seed),'--direction',side,'--environment','original']);children.append((side,directory,child,log))
  write_json(pair/'status.json',dict(status='training_specialists',seed=seed,processes={side:p.pid for side,d,p,l in children}))
  while any(p.poll()is None for side,d,p,l in children):
   if (root/'STOP').exists():
    for side,d,p,l in children:
     d.mkdir(exist_ok=True);(d/'STOP').touch()
   time.sleep(3)
  for side,d,p,l in children:l.close()
  if (root/'STOP').exists() or any(p.returncode for side,d,p,l in children):write_json(pair/'status.json',dict(status='stopped_or_failed',seed=seed));return
  parents=[]
  for side,d,p,l in children:
   if json.loads((d/'report.json').read_text())['status']!='completed':write_json(pair/'status.json',dict(status='specialist_not_complete',seed=seed));return
   source=d/'result.json.gz';bankfile=pair/(side+'-frozen-bank.json.gz');cover=export_bank(source,bankfile);write_json(pair/(side+'-splus-founder.json.gz'),cover.to_data());parents.append(bankfile)
  write_json(pair/'status.json',dict(status='training_bridge',seed=seed,parents=[str(p) for p in parents]))
  directory=pair/'bridge';child,log=start(directory,'static_agent_training.experimental.agent_s_bridge_experiment',['--seed',str(seed),'--parent-a',str(parents[0]),'--parent-b',str(parents[1])])
  write_json(pair/'status.json',dict(status='training_bridge',seed=seed,pid=child.pid))
  while child.poll()is None:
   if (root/'STOP').exists():directory.mkdir(exist_ok=True);(directory/'STOP').touch()
   time.sleep(3)
  log.close();write_json(pair/'status.json',dict(status='completed' if child.returncode==0 and json.loads((directory/'report.json').read_text())['status']=='completed' else 'stopped_or_failed',seed=seed,bridge=str(directory)))
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  futures=[pool.submit(worker,seed) for seed in seeds]
  for f in futures:f.result()
 statuses={str(seed):json.loads((root/f'seed-{seed}'/'status.json').read_text()) for seed in seeds};write_json(root/'summary.json',statuses)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--population',type=int,default=1000);p.add_argument('--generations',type=int,default=1000);p.add_argument('--episodes',type=int,default=500);a=p.parse_args();run(a.root,a.population,a.generations,a.episodes)
