"""Independent native architecture learning pilot, bounded and resumable."""
import argparse,random,json,time,math,hashlib,os,statistics
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_kernels import NativeKernels
from static_agent_training.experimental.agent_z_experiment import build,read_z_artifact
from static_agent_training.initialize import generate_term
from static_agent_training.evolution import TrainingConfig
from static_agent_training.structure_profiles import apply_structure_arguments
from static_agent_training.mutation import mutate_seed_pairs
from static_agent_training.experiment import write_json
from research.coherence_controls.run import task_set
from .neural_graph import IndexedGraph,NeuralGraphControl
from .neural_models import NeuralController,library

ARMS=('z_off','z_empirical','z_both','anonymous_both','mlp_empirical','gru_empirical')
MODES=dict(z_off='off',z_empirical='empirical',z_both='both',anonymous_both='both',mlp_empirical='empirical',gru_empirical='empirical')
CONFIG=apply_structure_arguments(TrainingConfig(),{'structure_preset':'baseline'})

def identity(data):return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def create_z(rng,cap):
 for attempt in range(1024):
  seeds=[(generate_term(rng,CONFIG.mutation),generate_term(rng,CONFIG.mutation)) for _ in range(CONFIG.initial_pairs)]
  budgets=[CONFIG.chain_budget]*len(seeds)
  m,stops=build(seeds,budgets,rng,NativeKernels(),2,CONFIG,family='agent-z-plus',width=24,categorical_actions=True,evolved_mode=True,balanced_interface=True)
  if len(m.ids)<=cap:return dict(kind='z',model=m,seeds=seeds,budgets=budgets,stops=stops,rejected=attempt)
 raise RuntimeError('No admissible initial structure within declared cap')

@lru_cache(maxsize=None)
def hidden_budget(cap,recurrent):
 target=59*cap;h=1
 while NeuralController.initialize(h+1,recurrent,random.Random(0)).parameter_count()<=target:h+=1
 return h

def initialize(arm,rng,cap):
 if arm.startswith('z_'):return create_z(rng,cap)
 if arm=='anonymous_both':
  rows=lambda w:[[rng.gauss(0,.5) for _ in range(w)] for _ in range(cap)]
  graph=IndexedGraph(tuple(f'neural:{i:08d}' for i in range(cap)),tuple(-1 if rng.random()<.1 else rng.randrange(cap) for _ in range(cap)))
  model=NeuralGraphControl(graph,rows(25),rows(24),regions=2,kernels=NativeKernels(),action_logits=rows(9),mode_logits=rows(1),balanced_input=True)
  return dict(kind='anonymous',model=model)
 recurrent=2 if arm=='gru_empirical' else 0
 return dict(kind='nn',model=NeuralController.initialize(hidden_budget(cap,recurrent),recurrent,rng))

def count_parameters(record):
 m=record['model']
 return m.parameter_count() if record['kind']=='nn' else 59*len(m.ids)

def data(record):return {**{k:v for k,v in record.items() if k!='model'},'model':record['model'].to_data()}

def load(d):
 d=dict(d);kind=d['kind'];raw=d.pop('model')
 m=NeuralController.from_data(raw) if kind=='nn' else NeuralGraphControl.from_data(raw) if kind=='anonymous' else AgentZPlus.from_data(raw,kernels=NativeKernels())
 return dict(d,model=m)

def mutate(record,rng,cap):
 m=record['model'];mut=CONFIG.mutation
 if record['kind']=='z':
  operators=dict(subtree=mut.subtree_probability,term=mut.term_probability,insert=mut.insertion_probability,delete=mut.deletion_probability)
  selected={name:rng.random()<p for name,p in operators.items()}
  seeds,budgets,_=mutate_seed_pairs(record['seeds'],record['budgets'],config=mut,selected=selected,seeds={name:rng.getrandbits(64) for name in operators})
  unchanged=seeds==record['seeds'] and budgets==record['budgets'];change=rng.random()<mut.weight_probability
  child,stops=build(seeds,budgets,rng,NativeKernels(),2,CONFIG,parent=m,inherited_structure=(m.structure,record['stops']) if unchanged else None,mutate_weights=change,family='agent-z-plus',width=24,categorical_actions=True,evolved_mode=True,balanced_interface=True)
  rejected=0
  if len(child.ids)>cap:
   rejected=1;seeds,budgets=record['seeds'],record['budgets']
   child,stops=build(seeds,budgets,rng,NativeKernels(),2,CONFIG,parent=m,inherited_structure=(m.structure,record['stops']),mutate_weights=change,family='agent-z-plus',width=24,categorical_actions=True,evolved_mode=True,balanced_interface=True)
  return dict(kind='z',model=child,seeds=seeds,budgets=budgets,stops=stops,rejected=rejected)
 child=load(data(record));cm=child['model']
 if record['kind']=='anonymous' and rng.random()<1-(1-.15)*(1-.1)*(1-.05)*(1-.05):
  edges=list(cm.structure.targets);j=rng.randrange(len(edges));edges[j]=-1 if rng.random()<.1 else rng.randrange(len(edges));cm.structure=IndexedGraph(cm.structure.labels,tuple(edges))
 if rng.random()<mut.weight_probability:
  if record['kind']=='nn':cm.weights+=np.array([rng.gauss(0,mut.weight_stddev) for _ in cm.weights])
  else:
   for name in ['embedding','continuation','action_logits','mode_logits']:
    setattr(cm,name,[[v+rng.gauss(0,mut.weight_stddev) for v in row] for row in getattr(cm,name)])
 return child

def evaluate(record,tasks,seed,mode,trace=False,return_weights=False):
 m=record['model'];tasks=list(tasks)
 if record['kind']=='nn':return m.evaluate(tasks,seed,mode,trace=trace,return_weights=return_weights)
 return m.kernels.evaluate(m,tasks,random.Random(seed),round_limit=64,empirical_rate=.05 if mode in ('empirical','both') else 0,structural_rate=.05 if mode in ('structural','both') else 0,trace=trace,return_weights=return_weights,metrics=True)

def metrics(result):
 tested=result['tested'];out=dict(success=result['successes']/result['episodes'],episodes=result['episodes'],actions_per_episode=result['actions']/result['episodes'],rounds_per_episode=result['rounds']/result['episodes'],prediction_count=tested,exact_prediction_accuracy=result['correct']/tested if tested else None)
 if 'trace' in result:
  records=result['trace']
  if records and isinstance(records[0],list):records=[e for row in records for e in row]
  mismatches=[e.get('mismatches',e.get('mismatched_bits')) for e in records]
  errors=sum(v for v in mismatches if v is not None and v>=0)
  out['bit_prediction_accuracy']=1-errors/(24*tested) if tested else None
 return out

def fullgrid(record):
 tasks=[(x,y) for x in range(-20,21) for y in range(-20,21) if x!=y];out={}
 for name,subset in [('mixed',tasks),('left',[t for t in tasks if t[1]<t[0]]),('right',[t for t in tasks if t[1]>t[0]]),('long',[t for t in tasks if abs(t[1]-t[0])>12])]:
  r=evaluate(record,subset,'architecture-final:'+name,'off',trace=True);out[name]=metrics(r)
 return out

def save_checkpoint(path,members,rng,history,generation,complete,signature):
 temporary=path/'checkpoint.tmp.json.gz'
 write_json(temporary,dict(signature=signature,generation=generation,complete=complete,rng=rng.getstate(),history=history,members=[data(m) for m in members]))
 temporary.replace(path/'checkpoint.json.gz')

def cell(output,seed,arm,settings):
 path=Path(output)/f'seed-{seed}'/arm;path.mkdir(parents=True,exist_ok=True)
 if (path/'FINAL.json').exists():return json.loads((path/'FINAL.json').read_text())
 signature=identity(dict(seed=seed,arm=arm,settings=settings));checkpoint=path/'checkpoint.json.gz'
 # ALL Z variants intentionally share the exact inherited initialization/mutation stream.
 rng=random.Random(f'architecture-population:{seed}:'+('z' if arm.startswith('z_') else arm))
 start=time.perf_counter()
 if checkpoint.exists():
  c=read_z_artifact(checkpoint)
  if c['signature']!=signature:raise ValueError('Resume configuration mismatch')
  members=[load(d) for d in c['members']];history=c['history'];first=c['generation']
  v,state,gauss=c['rng'];rng.setstate((v,tuple(state),gauss))
 else:
  members=[initialize(arm,rng,settings['cap']) for _ in range(settings['population'])];history=[];first=0
  save_checkpoint(path,members,rng,history,0,False,signature)
 held=task_set('architecture-held',settings['episodes'],'bridge','assessment')
 for generation in range(first,settings['generations']):
  tasks=task_set(f'architecture:{seed}:train:{generation}',settings['episodes'],'bridge')
  results=[evaluate(m,tasks,f'architecture:{seed}:replay:{generation}',MODES[arm]) for m in members]
  ranks=sorted(range(len(members)),key=lambda i:-results[i]['successes']);ranked=[members[i] for i in ranks]
  row=dict(generation=generation+1,mean=sum(r['successes'] for r in results)/(len(tasks)*len(members)),best=results[ranks[0]]['successes']/len(tasks),mean_parameters=statistics.mean(count_parameters(m) for m in members),max_parameters=max(count_parameters(m) for m in members),rejected_developments=sum(m.get('rejected',0) for m in members))
  if generation==0 or (generation+1)%10==0 or generation+1==settings['generations']:
   row['held_out_frozen']=metrics(evaluate(ranked[0],held,'architecture:held:replay','off'))['success']
   print(seed,arm,row,flush=True)
  history.append(row)
  if generation+1==settings['generations']:members=ranked
  else:
   parents=ranked[:max(1,len(ranked)//4)];members=[dict(parents[0],rejected=0)]
   while len(members)<settings['population']:members.append(mutate(rng.choice(parents),rng,settings['cap']))
  if (generation+1)%10==0 or generation+1==settings['generations']:save_checkpoint(path,members,rng,history,generation+1,generation+1==settings['generations'],signature)
  write_json(path/'history.json',history)
 champion=members[0];write_json(path/'champion.json.gz',data(champion))
 before=fullgrid(champion)
 adapt_tasks=task_set('architecture-adaptation-probe',1000,'bridge')
 learned=evaluate(champion,adapt_tasks,'architecture:adapt:replay',MODES[arm],return_weights=True)
 adapted=load(data(champion));am=adapted['model']
 if adapted['kind']=='nn':am.weights=np.array(learned['weights'])
 else:am.embedding=learned['embedding'];am.continuation=learned['continuation']
 after=fullgrid(adapted);write_json(path/'adapted-champion.json.gz',data(adapted))
 result=dict(seed=seed,arm=arm,mode=MODES[arm],parameters=count_parameters(champion),inherited_id=identity(data(champion)),before=before,after=after,adaptation=metrics(learned),history=history,seconds_this_process=time.perf_counter()-start,qualified=before['mixed']['success']>=.20)
 write_json(path/'FINAL.json',result);return result

def summary(output):
 output=Path(output);config=json.loads((output/'config.json').read_text());rows=[]
 for seed in config['seeds']:
  for arm in ARMS:
   p=output/f'seed-{seed}'/arm/'FINAL.json'
   if p.exists():rows.append(json.loads(p.read_text()))
 write_json(output/'results.json',rows)
 stats={}
 for arm in ARMS:
  selected=[r for r in rows if r['arm']==arm]
  if selected:
   vals=[r['before']['mixed']['success'] for r in selected]
   deltas=[r['after']['mixed']['success']-r['before']['mixed']['success'] for r in selected]
   stats[arm]=dict(n=len(vals),mean=statistics.mean(vals),median=statistics.median(vals),stdev=statistics.stdev(vals) if len(vals)>1 else None,adaptation_mean_change=statistics.mean(deltas),qualified=sum(r['qualified'] for r in selected))
 lookup={(r['seed'],r['arm']):r for r in rows};pairs={}
 for arm in ['anonymous_both','mlp_empirical','gru_empirical']:
  ds=[lookup[(s,'z_both')]['before']['mixed']['success']-lookup[(s,arm)]['before']['mixed']['success'] for s in config['seeds'] if (s,'z_both') in lookup and (s,arm) in lookup]
  if ds:
   rng=random.Random(932);boot=sorted(statistics.mean(rng.choices(ds,k=len(ds))) for _ in range(10000))
   pairs[arm]=dict(differences=ds,mean=statistics.mean(ds),bootstrap_95=[boot[249],boot[9749]],interpretation='exploratory; few ancestries; not a general architecture theorem')
 invariants=[]
 for seed in config['seeds']:
  if (seed,'z_off') in lookup and (seed,'z_empirical') in lookup:
   a,b=lookup[(seed,'z_off')],lookup[(seed,'z_empirical')]
   invariants.append(dict(seed=seed,champions_identical=a['inherited_id']==b['inherited_id'],goal_curves_identical=[r['mean'] for r in a['history']]==[r['mean'] for r in b['history']],frozen_scores_identical=a['before']==b['before']))
 write_json(output/'statistics.json',dict(groups=stats,paired_vs_z_both=pairs,empirical_invariance=invariants))
 lines=['# Independent native architecture-learning pilot','','This is a bounded pilot of named complete learning systems on the existing number line. It is not a proof of explanatory universality, a universal neural separation, or a causal isolation of lambda coherence from all search-operator effects. All agents start fresh. All inference/lifetime updates run on native CPU.','',f"Budget per cell: {config['settings']['population']} candidates x {config['settings']['generations']} generations x {config['settings']['episodes']} episodes. Seeds {config['seeds']}. Parameter ceiling {59*config['settings']['cap']}; actual usage reported. Speciation and merging off in every arm; top-quarter parent pool, one elite. See PROTOCOL.md for deliberate restrictions and unequal parameter usage.",'', '| Seed | Arm | Parameters | Frozen mixed | Left | Right | After adaptation |','|---:|---|---:|---:|---:|---:|---:|']
 for r in rows:lines.append(f"|{r['seed']}|{r['arm']}|{r['parameters']}|{100*r['before']['mixed']['success']:.2f}%|{100*r['before']['left']['success']:.2f}%|{100*r['before']['right']['success']:.2f}%|{100*r['after']['mixed']['success']:.2f}%|")
 lines+=['','## Group results','', '| Arm | Seeds | Mean frozen mixed | SD | Mean adaptation change |','|---|---:|---:|---:|---:|']
 for arm,r in stats.items():lines.append(f"|{arm}|{r['n']}|{100*r['mean']:.2f}%|{100*r['stdev']:.2f} pp|{100*r['adaptation_mean_change']:+.2f} pp|" if r['stdev'] is not None else f"|{arm}|{r['n']}|{100*r['mean']:.2f}%|pending|{100*r['adaptation_mean_change']:+.2f} pp|")
 lines+=['','## Limits and interpretation','','A shared resource ceiling is used, NOT exact parameter equality: lambda models can use fewer states than the cap. Anonymous graphs have their own local edge-mutation rule; neural controllers have numeric evolution and conventional online prediction gradients. These are complete-system comparisons. Z+ structural learning is an extra objective absent from neural models; z_empirical separates that objective. Conditional prediction accuracy depends on policy coverage and is not an environment-wide explanatory metric. The number-line observation contains displacement, so good scores need not imply explanatory inference.','', 'A prespecified competence flag requires at least 20% frozen mixed success. Failure flags a weak-skill pilot, not a theoretical refutation. Few paired seeds give exploratory bootstrap intervals only. Positive or negative pilot differences cannot establish general superiority over neural architectures.','',f'Completed {len(rows)}/{len(config["seeds"])*len(ARMS)} cells. Full per-candidate checkpoints, inherited/adapted champions, histories and per-cell measurements are retained. Held-out results never select champions.']
 (output/'REPORT.md').write_text('\n'.join(lines)+'\n');return rows

def run(output,seeds=(101,211,307),population=48,generations=80,episodes=160,cap=32,workers=2):
 output=Path(output);output.mkdir(parents=True,exist_ok=True);settings=dict(population=population,generations=generations,episodes=episodes,cap=cap)
 config=dict(protocol='independent-native-architecture-pilot-v1',settings=settings,seeds=list(seeds),arms=list(ARMS),workers=workers,backend='full native CPU',scope='validated bounded pilot, not an architecture-separation theorem')
 if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=config:raise ValueError('Changed run configuration')
 write_json(output/'config.json',config)
 files=[p for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')]+[Path(__file__).with_name('native_nn.cpp')]+[Path(f) for f in ['static_agent_training/experimental/agent_z.py','static_agent_training/experimental/agent_z_plus.py','static_agent_training/experimental/agent_z_experiment.py','static_agent_training/experimental/agent_z_kernels.py','static_agent_training/experimental/agent_z_environment.py','static_agent_training/native/evaluate_agent_z.cpp','static_agent_training/mutation.py','static_agent_training/engine.py','static_agent_training/reduction.py','static_agent_training/initialize.py','static_agent_training/evolution.py','static_agent_training/structure_profiles.py','research/coherence_controls/run.py']]
 hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
 if (output/'source-hashes.json').exists() and json.loads((output/'source-hashes.json').read_text())!=hashes:raise ValueError('Source changed; refusing to mix implementations on resume')
 snapshot=output/'source'
 for f in files:
  dest=snapshot/f;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes())
 write_json(output/'source-hashes.json',hashes)
 (output/'PROTOCOL.md').write_bytes(Path(__file__).with_name('PROTOCOL.md').read_bytes())
 library();summary(output);write_json(output/'status.json',dict(status='running',pid=os.getpid(),total=len(seeds)*len(ARMS)))
 with ProcessPoolExecutor(max_workers=workers) as pool:
  futures={pool.submit(cell,str(output),seed,arm,settings):(seed,arm) for seed in seeds for arm in ARMS}
  for future in as_completed(futures):
   seed,arm=futures[future]
   try:r=future.result()
   except BaseException as e:
    write_json(output/'status.json',dict(status='failed',seed=seed,arm=arm,error=str(e)));raise
   print('CELL COMPLETE',seed,arm,r['before']['mixed']['success'],flush=True);rows=summary(output)
   write_json(output/'status.json',dict(status='running',pid=os.getpid(),completed=len(rows),total=len(seeds)*len(ARMS)))
 rows=summary(output);write_json(output/'status.json',dict(status='completed',completed=len(rows),total=len(seeds)*len(ARMS)));return rows

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);p.add_argument('--seeds',type=int,nargs='+',default=[101,211,307]);p.add_argument('--population',type=int,default=48);p.add_argument('--generations',type=int,default=80);p.add_argument('--episodes',type=int,default=160);p.add_argument('--cap',type=int,default=32);p.add_argument('--workers',type=int,default=2);a=p.parse_args();run(a.output,seeds=a.seeds,population=a.population,generations=a.generations,episodes=a.episodes,cap=a.cap,workers=a.workers)
if __name__=='__main__':main()
