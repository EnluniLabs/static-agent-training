"""Resumable J left/right -> mixed bridge -> 2D bridge evolutionary pipeline."""
import argparse, concurrent.futures, json, os, subprocess, sys, time
from pathlib import Path
from static_agent_training.experiment import write_json
from static_agent_training.experimental.agent_z_experiment import read_z_artifact

def run(root, population=1000, generations=1000, grid_generations=2000, episodes=500, seed=11):
 root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
 config=dict(seed=seed,population=population,specialist_generations=generations,bridge_generations=generations,grid_generations=grid_generations,episodes=episodes,learning='off',backend='gpu',speciation=True,structure_preset='baseline',link_mutation_rate=.05,parent_selection='final training champion; no held-out selection',grid_initialization='entire final mixed bridge population, unchanged frozen banks',capacity_caveat='J independently generates seed pairs rather than coherent development; initial capacities are not matched to S+')
 if (root/'config.json').exists() and read_z_artifact(root/'config.json')!=config:raise ValueError('Pipeline config differs')
 write_json(root/'config.json',config)
 def stage(name,module,target,extra):
  directory=root/name
  if name in ('left','right') and (root/'specialists-accepted.json').exists():return
  if (directory/'report.json').exists() and read_z_artifact(directory/'report.json')['status']=='completed':return
  if (root/'STOP').exists():raise RuntimeError('Pipeline STOP requested')
  cmd=[sys.executable,'-u','-m',module,'--generations',str(target)]
  if (directory/'checkpoint.json.gz').exists():cmd+=['--resume',str(directory)]
  else:cmd+=['--workspace-directory',str(directory),'--population',str(population),'--episodes',str(episodes),'--seed',str(seed),'--backend','gpu','--learning','off','--speciation']+extra
  with open(root/(name+'.log'),'ab',buffering=0) as log:
   child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   write_json(root/(name+'-process.json'),dict(pid=child.pid,command=cmd))
   while child.poll() is None:
    if (root/'STOP').exists():directory.mkdir(exist_ok=True);(directory/'STOP').touch()
    time.sleep(2)
  if child.returncode or read_z_artifact(directory/'report.json')['status']!='completed':raise RuntimeError(name+' stopped or failed; see '+str(root/(name+'.log')))
 def status(s):write_json(root/'status.json',dict(status=s,pid=os.getpid(),config=config))
 try:
  status('training_specialists')
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   futures=[pool.submit(stage,side,'static_agent_training.experimental.agent_j_experiment',generations,['--direction',side]) for side in ['left','right']]
   for f in futures:f.result()
  status('training_mixed_bridge')
  stage('bridge','static_agent_training.experimental.agent_j_bridge_experiment',generations,['--parent-a',str(root/'left-selected.json.gz') if (root/'left-selected.json.gz').exists() else str(root/'left/result.json.gz'),'--parent-b',str(root/'right-selected.json.gz') if (root/'right-selected.json.gz').exists() else str(root/'right/result.json.gz')])
  source=root/'bridge/checkpoint.json.gz';seedfile=root/'grid-seed-population.json.gz'
  if not seedfile.exists():
   cp=read_z_artifact(source)
   write_json(seedfile,dict(schema_version='crt-agent-j-bridge-population-v1',source_type='full_final_bridge_checkpoint',name=root.name,members=cp['population'],config=cp['settings']))
   write_json(root/'grid-provenance.json',dict(source_checkpoint=str(source),source_generations=len(cp['history']),members=len(cp['population']),banks_unchanged=True,motor_mapping='existing grid-2d adapter; same as S bridge 2D run',evolution_rng='new stage seeded with same seed'))
  status('training_grid_2d')
  stage('grid-2d','static_agent_training.experimental.agent_j_bridge_experiment',grid_generations,['--environment','grid-2d','--initial-population',str(seedfile)])
  status('completed')
 except BaseException as e:
  write_json(root/'status.json',dict(status='stopped' if (root/'STOP').exists() else 'failed',error=str(e),pid=os.getpid(),config=config));raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--population',type=int,default=1000);p.add_argument('--generations',type=int,default=1000);p.add_argument('--grid-generations',type=int,default=2000);p.add_argument('--episodes',type=int,default=500);p.add_argument('--seed',type=int,default=11);a=p.parse_args();run(a.root,a.population,a.generations,a.grid_generations,a.episodes,a.seed)
