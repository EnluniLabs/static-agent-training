"""Frozen assessment dispatch for retained S+/J populations."""
import hashlib,json,os,random,time,statistics
from pathlib import Path
from .populations import read_population
from .experiment import write_json

def run(paths,output,*,environment='original',episodes=200,seed=48,workers=4,boundary_mode='clamp'):
 if type(episodes)is not int or episodes<1 or environment not in ('original','grid-2d') or boundary_mode!='clamp':raise ValueError('Choose positive episode count, clamped original/grid-2d world')
 from .experimental.agent_j import AgentJ,evaluate as eval_j
 from .experimental.agent_j_bridge import AgentJBridge,evaluate as eval_j_bridge
 from .experimental.agent_s_plus import AgentSPlus,evaluate as eval_plus
 from .experimental.agent_s import AgentS,evaluate as eval_s
 from .experimental.agent_s_bridge import AgentSBridge,evaluate as eval_bridge
 classes={c.schema:(c,f) for c,f in [(AgentJ,eval_j),(AgentJBridge,eval_j_bridge),(AgentSPlus,eval_plus),(AgentS,eval_s),(AgentSBridge,eval_bridge)]};rng=random.Random(seed);positions=list(range(49)) if environment=='grid-2d' else list(range(-20,21));tasks=[]
 for _ in range(episodes):
  start=rng.choice(positions);goal=rng.choice([v for v in positions if v!=start]);tasks.append((start,goal))
 output=Path(output);output.mkdir(parents=True,exist_ok=True);report=dict(schema_version='crt-frozen-assessment-v1',status='running',pid=os.getpid(),config=dict(environment=environment,episodes=episodes,seed=seed,backend='native',workers=workers,boundary_mode='clamp'),learning=False,evolution=False,tasks=tasks,task_source='shared uniform tasks; includes training and held-out targets',progress=dict(completed_animals=0,total_animals=0),populations=[]);inputs=[]
 for i,path in enumerate(paths):
  path=Path(path);raw=path.read_bytes();snapshot=output/'inputs'/f'{i:03d}.json.gz';snapshot.parent.mkdir(exist_ok=True);snapshot.write_bytes(raw);data=read_population(snapshot);inputs.append((path,snapshot,data,hashlib.sha256(raw).hexdigest()));report['progress']['total_animals']+=len(data['members'])
 def save():report['updated']=time.time();write_json(output/'report.json',report)
 save()
 try:
  for path,snapshot,data,digest in inputs:
   pop=dict(name=data.get('name',path.stem),source=str(path),snapshot=str(snapshot),sha256=digest,model=data['config']['model'],count=len(data['members']),individuals=[]);report['populations'].append(pop)
   for i,member in enumerate(data['members']):
    cls,evaluate=classes[member['individual']['schema_version']];m=cls.from_data(member['individual']);before=m.to_data()
    if cls is AgentS:
     if environment!='original':raise ValueError('Use S+ or J for grid assessment')
     result=evaluate(m,tasks,seed=f'assessment:{seed}:{i}',learning='off')
    else:result=evaluate(m,tasks,seed=f'assessment:{seed}:{i}',learning='off',environment=environment)
    assert m.to_data()==before and not result.get('input_corrections',0)
    pop['individuals'].append(dict(index=i,source_generation=member.get('generation'),assessment=dict(fitness=result['successes']/episodes,rounds=result['rounds'],actions=result['actions'],tested=result['tested'],prediction_accuracy=result['correct']/result['tested'] if result['tested'] else None,empirical_updates=0,conflicts=0)))
    vals=[r['assessment']['fitness'] for r in pop['individuals']];pop.update(completed=len(vals),mean_success=statistics.mean(vals),best_success=max(vals),worst_success=min(vals));report['progress']['completed_animals']+=1;save()
   assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
  report['status']='completed';save()
 except BaseException:
  report['status']='failed';save();raise
 return report
