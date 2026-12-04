"""Matched native feedback-access and actual-capacity sensitivity pilot."""
import argparse,hashlib,json,os,random,statistics,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .runtime import evaluate as feedback_evaluate,library,VARIANTS
from research.architecture_comparison.run_comparison import create_z,mutate,data,load,identity,count_parameters,save_checkpoint,metrics
from research.architecture_comparison.neural_models import NeuralController
from research.coherence_controls.run import task_set
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

Z_ARMS=tuple(v+"__"+m for v in VARIANTS for m in ("off","both"))
ARMS=Z_ARMS+("mlp_actual","gru_actual")
PREVIOUS=Path("runs/independent-native-architecture-pilot-20261203-163910")

def initialize(arm,rng,settings,seed):
 if arm in Z_ARMS:return create_z(rng,settings['cap'])
 recurrent=2 if arm=='gru_actual' else 0;budget=settings['neural_budgets'][str(seed)]
 h=1
 while NeuralController.initialize(h+1,recurrent,random.Random(0)).parameter_count()<=budget:h+=1
 return dict(kind='nn',model=NeuralController.initialize(h,recurrent,rng))

def evaluate(record,tasks,seed,mode,variant,trace=False,return_weights=False):
 m=record['model']
 if record['kind']=='nn':return m.evaluate(tasks,seed,mode,trace=trace,return_weights=return_weights)
 return feedback_evaluate(m,tasks,seed,mode,variant,trace=trace,return_weights=return_weights)

def assess(record,variant):
 tasks=[(x,y) for x in range(-20,21) for y in range(-20,21) if x!=y];out={}
 for name,subset in [('mixed',tasks),('left',[t for t in tasks if t[1]<t[0]]),('right',[t for t in tasks if t[1]>t[0]]),('long',[t for t in tasks if abs(t[1]-t[0])>12])]:
  replicates=[]
  for replay in range(3):
   r=evaluate(record,subset,f'feedback:final:{name}:{replay}','off',variant,trace=True)
   result=metrics(r)
   for key in ['feedback_rounds','feedback_activations','chain_emissions','max_active']:
    if key in r:result[key]=r[key]
   replicates.append(result)
  out[name]={'success':statistics.mean(r['success'] for r in replicates),'replicates':replicates}
 return out

def cell(output,seed,arm,settings):
 path=Path(output)/f'seed-{seed}'/arm;path.mkdir(parents=True,exist_ok=True)
 if (path/'FINAL.json').exists():return json.loads((path/'FINAL.json').read_text())
 signature=identity(dict(seed=seed,arm=arm,settings=settings));checkpoint=path/'checkpoint.json.gz'
 name='z' if arm in Z_ARMS else 'mlp_empirical' if arm=='mlp_actual' else 'gru_empirical'
 rng=random.Random(f'architecture-population:{seed}:'+name)
 variant,mode=arm.split('__') if arm in Z_ARMS else ('original','empirical')
 start=time.perf_counter()
 if checkpoint.exists():
  c=read_z_artifact(checkpoint)
  if c['signature']!=signature:raise ValueError('Resume configuration mismatch')
  members=[load(d) for d in c['members']];history=c['history'];first=c['generation'];v,state,g=c['rng'];rng.setstate((v,tuple(state),g))
 else:
  members=[initialize(arm,rng,settings,seed) for _ in range(settings['population'])];history=[];first=0
  save_checkpoint(path,members,rng,history,0,False,signature)
 held=task_set('architecture-held',settings['episodes'],'bridge','assessment')
 for generation in range(first,settings['generations']):
  tasks=task_set(f'architecture:{seed}:train:{generation}',settings['episodes'],'bridge')
  results=[evaluate(m,tasks,f'architecture:{seed}:replay:{generation}',mode,variant) for m in members]
  ranks=sorted(range(len(members)),key=lambda i:-results[i]['successes']);ranked=[members[i] for i in ranks]
  costs={k:sum(r[k] for r in results) if all(k in r for r in results) else None for k in ['actions','rounds','tested','feedback_rounds','feedback_activations','chain_emissions']}
  row=dict(generation=generation+1,mean=sum(r['successes'] for r in results)/(len(tasks)*len(members)),best=results[ranks[0]]['successes']/len(tasks),mean_parameters=statistics.mean(count_parameters(m) for m in members),max_parameters=max(count_parameters(m) for m in members),costs=costs)
  if generation==0 or (generation+1)%10==0 or generation+1==settings['generations']:
   row['held_out_frozen']=metrics(evaluate(ranked[0],held,'architecture:held:replay','off',variant))['success'];print(seed,arm,row,flush=True)
  history.append(row)
  if generation+1==settings['generations']:members=ranked
  else:
   parents=ranked[:max(1,len(ranked)//4)];members=[dict(parents[0],rejected=0)]
   while len(members)<settings['population']:members.append(mutate(rng.choice(parents),rng,settings['cap']))
  if (generation+1)%10==0 or generation+1==settings['generations']:save_checkpoint(path,members,rng,history,generation+1,generation+1==settings['generations'],signature)
  write_json(path/'history.json',history)
 champion=members[0];write_json(path/'champion.json.gz',data(champion));before=assess(champion,variant)
 learned=evaluate(champion,task_set('architecture-adaptation-probe',1000,'bridge'),'architecture:adapt:replay',mode,variant,trace=True,return_weights=True)
 adapted=load(data(champion))
 if champion['kind']=='nn':adapted['model'].weights=np.array(learned['weights'])
 else:adapted['model'].embedding=learned['embedding'];adapted['model'].continuation=learned['continuation']
 after=assess(adapted,variant);write_json(path/'adapted-champion.json.gz',data(adapted))
 cross={v:(before if v==variant else assess(champion,v)) for v in VARIANTS} if champion['kind']=='z' else None
 costs={k:sum(r['costs'][k] for r in history) if all(r['costs'][k] is not None for r in history) else None for k in history[0]['costs']}
 result=dict(seed=seed,arm=arm,variant=variant,mode=mode,parameters=count_parameters(champion),inherited_id=identity(data(champion)),before=before,after=after,cross_runtime=cross,adaptation=metrics(learned),history=history,training_costs=costs,seconds_this_process=time.perf_counter()-start)
 write_json(path/'FINAL.json',result);return result

def summarize(output):
 output=Path(output);config=json.loads((output/'config.json').read_text());rows=[]
 for seed in config['seeds']:
  for arm in ARMS:
   p=output/f'seed-{seed}'/arm/'FINAL.json'
   if p.exists():rows.append(json.loads(p.read_text()))
 write_json(output/'results.json',rows)
 groups={}
 for arm in ARMS:
  chosen=[r for r in rows if r['arm']==arm]
  if chosen:
   vals=[r['before']['mixed']['success'] for r in chosen]
   groups[arm]=dict(n=len(vals),mean=statistics.mean(vals),stdev=statistics.stdev(vals) if len(vals)>1 else None,median=statistics.median(vals),mean_parameters=statistics.mean(r['parameters'] for r in chosen))
 write_json(output/'statistics.json',dict(groups=groups));return rows

def run(output,seeds=(101,211,307),population=48,generations=80,episodes=160,cap=32,workers=2):
 output=Path(output);output.mkdir(parents=True,exist_ok=True)
 budgets={str(s):json.loads((PREVIOUS/f'seed-{s}/z_both/FINAL.json').read_text())['parameters'] for s in seeds}
 settings=dict(population=population,generations=generations,episodes=episodes,cap=cap,neural_budgets=budgets)
 config=dict(protocol='bounded-feedback-access-v1',seeds=list(seeds),settings=settings,arms=list(ARMS),workers=workers,backend='full native CPU',previous_capacity_source=str(PREVIOUS),evaluation_replicates=3)
 if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=config:raise ValueError('Changed run configuration')
 write_json(output/'config.json',config)
 files=list(Path(__file__).parent.glob('*.py'))+[Path(__file__).with_name('native_feedback.cpp')]
 files+=list(Path('research/architecture_comparison').glob('*.py'))+[Path('research/architecture_comparison/native_nn.cpp')]
 files += [Path(f) for f in ['static_agent_training/native/evaluate_agent_z.cpp','static_agent_training/experimental/agent_z.py','static_agent_training/experimental/agent_z_plus.py','static_agent_training/experimental/agent_z_kernels.py','static_agent_training/experimental/agent_z_environment.py','static_agent_training/experimental/agent_z_experiment.py','static_agent_training/mutation.py','static_agent_training/evolution.py','static_agent_training/initialize.py','static_agent_training/engine.py','static_agent_training/reduction.py','static_agent_training/structure_profiles.py','research/coherence_controls/run.py']]
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 if (output/'source-hashes.json').exists() and json.loads((output/'source-hashes.json').read_text())!=hashes:raise ValueError('Source changed; refusing mixed-version resume')
 for p in files:
  dest=output/'source'/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
 write_json(output/'source-hashes.json',hashes)
 (output/'PROTOCOL.md').write_bytes(Path(__file__).with_name('PROTOCOL.md').read_bytes())
 library();summarize(output);write_json(output/'status.json',dict(status='running',pid=os.getpid(),total=len(seeds)*len(ARMS)))
 with ProcessPoolExecutor(max_workers=workers) as pool:
  jobs={pool.submit(cell,str(output),s,a,settings):(s,a) for s in seeds for a in ARMS}
  for job in as_completed(jobs):
   try:r=job.result()
   except BaseException as e:
    write_json(output/'status.json',dict(status='failed',cell=jobs[job],error=repr(e)));raise
   print('CELL COMPLETE',r['seed'],r['arm'],r['before']['mixed']['success'],flush=True)
   rows=summarize(output);write_json(output/'status.json',dict(status='running',pid=os.getpid(),completed=len(rows),total=len(seeds)*len(ARMS)))
 rows=summarize(output);write_json(output/'status.json',dict(status='completed',completed=len(rows),total=len(seeds)*len(ARMS)));return rows

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--population',type=int,default=48);p.add_argument('--generations',type=int,default=80);p.add_argument('--episodes',type=int,default=160);p.add_argument('--workers',type=int,default=2)
 a=p.parse_args();run(a.output,population=a.population,generations=a.generations,episodes=a.episodes,workers=a.workers)
if __name__=='__main__':main()
